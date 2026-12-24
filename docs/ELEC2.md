# Zbiór Elec2

**Status: dane, cechy i modele bazowe gotowe i przetestowane. Metody fuzji sprawdzone tylko na okresie strojenia.**
Okres testowy (paczki 566-943) nie był używany poza kontrolą danych. Listy cech nie potwierdziła jeszcze promotorka.

## Co to za dane

Zbiór opisuje rynek energii elektrycznej w Nowej Południowej Walii (Australia) od 7 maja 1996 do 5 grudnia 1998. Jeden
wiersz to pół godziny, a jedna paczka to jeden dzień, czyli 48 wierszy. Razem to 45 312 wierszy i 944 paczki. Wiersze
i paczki są numerowane od 0, w kolejności z pliku.

**Etykieta UP** oznacza, że cena jest wyższa od średniej z 48 poprzednich cen. Etykieta DOWN oznacza, że nie jest.

| Informacja | Wartość |
|---|---|
| Źródło | [OpenML, zbiór 151](https://www.openml.org/d/151), nazwa `electricity`, wersja 1 |
| Licencja podana przez OpenML | `Public` |
| Autorzy podani przez OpenML | M. Harries, J. Gama, A. Bifet |
| Plik lokalny | `data/elec2.csv`, poza Git |
| SHA-256 pliku lokalnego | `371ea0992c2c50bd9f63102dc5b7e1d486aa3203de2ec2eed12c5a05fe8cca1a` |

`Public` to dosłowny wpis z OpenML, bez dokładniejszych warunków.

## Kontrola danych

Polecenie `python -m adaptive_fusion.elec2_data` zatrzymuje się z komunikatem, gdy coś się nie zgadza. **Pobrany plik
przeszedł wszystkie kontrole:**

- 45 312 wierszy, oczekiwane kolumny, brak pustych wartości,
- udział UP równy 42,45%,
- etykieta zgodna z regułą w każdym wierszu od 48,
- ostatni dzień to 5 grudnia 1998, a jedyny powtórzony dzień to paczka 363.

## Znane wady danych

- **Powtórzony dzień.** Paczka 363 (wiersze 17 424-17 471) ma tę samą datę co paczka 362: 4 maja 1997. Jest też prawie
  dokładną kopią jej wartości: zgadza się 48 z 48 wartości zapotrzebowania i 47 z 48 cen. Zostawiamy ją w danych. Leży
  w okresie uczenia, więc nie wpływa na ocenę metod, a stanowi 48 z 18 048 wierszy, na których uczą się modele.
- **Przesunięty dzień tygodnia.** Kolumna `day` liczy dalej mimo powtórki, więc od paczki 363 wyprzedza kalendarz o jeden
  dzień. Dlatego datę liczymy z numeru paczki $b$: 7 maja 1996 + $b$ dni dla $b \le 362$ i 7 maja 1996 + $(b - 1)$ dni
  dla $b \ge 363$.
- **Wadliwa kolumna `date`.** Jej wartości nie rosną równo z dniami, więc nigdy po niej nie sortujemy.
- **Stałe kolumny.** `vicprice`, `vicdemand` i `transfer` nie zmieniają się w pierwszych 17 424 wierszach, czyli prawie
  w całym okresie uczenia. Model nie mógłby się z nich niczego nauczyć, więc ich nie używamy.
- **Skalowanie do przedziału 0-1.** Wartości przeskalowano przed publikacją (OpenML podaje, że zrobił to A. Bifet),
  prawdopodobnie na podstawie całego okresu. Najmniejsza i największa wartość mogą więc pochodzić z przyszłości. Nie
  zmienia to etykiet, bo porównanie ceny ze średnią nie zależy od takiego skalowania.

## Zasada braku wycieku

Bieżąca cena od razu zdradza etykietę. Prognoza dla wiersza $i$ może więc korzystać z cen i zapotrzebowania **tylko
z wierszy przed $i$** oraz z kalendarza.

Poprzednia cena zdradza poprzednią etykietę i to jest dozwolone. Modele bazowe prognozują pół godziny naprzód, a metody
fuzji poznają etykiety raz dziennie, po całej paczce.

Gdy etykiety są opóźnione o $k$ paczek (`label_delay`), ceny, zapotrzebowanie i poprzednia etykieta są cofane o dalsze
$48k$ wierszy. Bez tego wyniki byłyby zbyt dobre. Na przykład przy $k = 2$ najnowszy dozwolony wiersz to $i - 97$.

## Cechy: dwie wersje

$P$ to cena (`nswprice`), a $Z$ to zapotrzebowanie (`nswdemand`). $m_P$ i $s_P$ to średnia i odchylenie standardowe
(dzielnik 48) ceny z wierszy od $i-48$ do $i-1$, a $m_Z$ i $s_Z$ to samo dla zapotrzebowania.

### Wersja główna: „relative”

Cechy mówią, jak daleko ostatnie wartości są od swojej średniej z ostatniej doby. Tak samo zbudowana jest etykieta.

| Cecha | Wzór |
|---|---|
| `price_relative_1` | $(P_{i-1} - m_P) / (s_P + 0{,}0001)$ |
| `price_relative_2` | $(P_{i-2} - m_P) / (s_P + 0{,}0001)$ |
| `price_relative_48` | $(P_{i-48} - m_P) / (s_P + 0{,}0001)$ |
| `demand_relative_1` | $(Z_{i-1} - m_Z) / s_Z$ |
| `demand_relative_48` | $(Z_{i-48} - m_Z) / s_Z$ |
| `previous_label` | poprzednia etykieta $y_{i-1}$: 0 albo 1 |
| `time_sin`, `time_cos`, `weekend` | kalendarz, jak niżej |

Stała 0,0001 chroni przed ogromnymi wartościami w dniach, w których cena prawie stoi. Gdy $s_Z = 0$, program zatrzymuje się
z komunikatem. W paczkach 0-565 to się nie zdarza.

### Wersja druga: „levels”

To niezmieniony zestaw z pierwszego sprawdzenia, czyli same poziomy cen i zapotrzebowania.

| Cecha | Znaczenie |
|---|---|
| `price_lag_1`, `price_lag_2`, `price_lag_48` | $P$ z wierszy $i-1$, $i-2$ i $i-48$ |
| `price_mean_48` | średnia $P$ z wierszy od $i-48$ do $i-1$, czyli dokładnie próg z definicji etykiety |
| `price_std_48` | odchylenie standardowe $P$ z tych samych wierszy (dzielnik 48) |
| `demand_lag_1`, `demand_lag_48` | $Z$ z wierszy $i-1$ i $i-48$ |
| `demand_mean_48` | średnia $Z$ z wierszy od $i-48$ do $i-1$ |
| `time_sin`, `time_cos` | pora dnia: sinus i cosinus z $2\pi h / 48$, gdzie $h$ to reszta z dzielenia numeru wiersza przez 48 |
| `weekend` | 1 w sobotę i niedzielę |

### Po co dwie wersje

Zawsze podajemy wyniki obu, bo odpowiadają na różne pytania:

- **„relative”**: modele tracą na zmianie cen dużo mniej, więc zmienianie wag ma niewiele do zyskania. Pytanie brzmi: czy
  fuzja nie szkodzi, gdy zmienianie wag nie jest potrzebne?
- **„levels”**: modele mocno tracą na zmianie cen. Pytanie brzmi: czy fuzja wtedy pomaga?

### Dlaczego poziomy zawiodły

Etykieta porównuje cenę ze średnią z ostatniej doby, a modele z cechami „levels” nauczyły się konkretnych poziomów cen. Po
okresie uczenia poziom spadł: średnia cena to 0,0696 w okresie uczenia, 0,0468 w rozgrzewce i 0,0417 w części ocenianej.
Zwykła cena z nowego okresu wyglądała więc dla modeli jak niska, i zaniżały one prawdopodobieństwo UP. Cechy „relative” nie
zależą od poziomu cen: po pomnożeniu wszystkich cen przez 2 nie zmieniają się, jeśli pominąć stałą 0,0001.

### Kiedy podjęto te decyzje

- Drugą wersję cech, szersze [siatki](METHOD.md#siatki-po-24-ustawienia) i nową $\delta$ wprowadzono **po zobaczeniu
  wyników** pierwszego sprawdzenia na paczkach 440-565.
- Sam zestaw cech „relative” wybrano poza tym repozytorium, wyłącznie po Log Loss na paczkach 301-376. Na paczkach 440-565
  zestawów cech nie porównywano i nie poprawiano.
- Paczki 566-943 pozostały nietknięte.
- Promotorka jeszcze tych zmian nie potwierdziła.

Listy cech są w `config/default.toml` (sekcja `[elec2.features]`), a wzory w tabeli `FEATURES` w `elec2_features.py`.

### Przykład

Wiersz 4812 z okresu uczenia to 15 sierpnia 1996, czwartek, $h = 12$.

- Poprzednie ceny: $P_{i-1} = P_{i-2} = 0{,}042602$, a cena sprzed doby to $0{,}074216$. $m_P = 0{,}066450$ i
  $s_P = 0{,}022179$.
- Zapotrzebowanie: $0{,}261083$ pół godziny wcześniej i $0{,}396459$ dobę wcześniej. $m_Z = 0{,}461749$ i
  $s_Z = 0{,}114489$.
- Cechy „levels” to wprost te liczby.
- Cechy „relative”:
  - cena: $(0{,}042602 - 0{,}066450) / 0{,}022279 = -1{,}0704$ (dwa razy) i $(0{,}074216 - 0{,}066450) / 0{,}022279 = 0{,}3486$,
  - zapotrzebowanie: $(0{,}261083 - 0{,}461749) / 0{,}114489 = -1{,}7527$ i $(0{,}396459 - 0{,}461749) / 0{,}114489 = -0{,}5703$,
  - poprzednia etykieta: 0 (DOWN).
- Pora dnia: sinus 1, cosinus 0. Weekend: 0.
- Bieżąca cena, $0{,}067581$, **nie jest żadną z cech**. Jest wyższa od średniej, więc etykieta to UP. Po zamianie tej ceny
  na 0,9 i odwróceniu etykiety cechy wiersza 4812 się nie zmieniają, a zmieniają się dopiero cechy wiersza 4813.

## Podział

| Okres | Paczki | Liczba paczek | Do czego służy |
|---|---|---|---|
| uczenie | 0-376 | 377 | uczenie modeli bazowych; paczka 0 jest pominięta, bo nie ma pełnej historii |
| w tym walidacja | 283-376 | 94 | wybór ustawień modeli bazowych |
| strojenie, rozgrzewka | 377-439 | 63 | metody działają, ale ich błąd się nie liczy |
| strojenie, część oceniana | 440-565 | 126 | wybór ustawień i ocena metod fuzji |
| test | 566-943 | 378 | używany raz, w końcowych eksperymentach |

Funkcja wczytująca dane domyślnie nie czyta niczego po paczce 565. Okres testowy wymaga jawnego `include_test=True`, a tego
nie używa jeszcze żadne polecenie.

## Punkty odniesienia

Etykiety na tym zbiorze długo się powtarzają. Žliobaitė (2013) podaje, że samo powtarzanie poprzedniej etykiety daje na
całym zbiorze 85,3% trafności, i zaleca porównywać z tym każdą metodę. Dlatego mamy dwa dodatkowe punkty:

- **powtórzona poprzednia etykieta**, dla której liczymy tylko trafność,
- **P(UP) przy znanej poprzedniej etykiecie**, czyli dwie liczby z okresu uczenia: 0,1377 po DOWN i 0,8230 po UP.

Przy opóźnieniu $k$ poprzednia etykieta pochodzi z wiersza $i - 1 - 48k$.

## Wyniki na okresie strojenia

Prawdziwe prawdopodobieństwa nie są tu znane. Główną miarą jest więc Brier Score, a dodatkowymi Log Loss i trafność przy
progu 0,5. Wszystkie liczby dotyczą paczek 440-565.

**To jeden krótki okres jednego zbioru, więc wnioski są wstępne.**

### Modele bazowe

Ustawienia wybrano po najmniejszym Log Loss na paczkach 283-376: LR `C` = 10; RF `min_samples_leaf` = 20, wszystkie cechy;
XGB `max_depth` = 4, 300 drzew; MLP 32 neurony, `alpha` = 1. Każdy model ma co najmniej jedną wartość na brzegu siatki.
Siatek nie rozszerzaliśmy.

Prognozy bez korekty:

| Prognoza | Brier Score | Log Loss | Trafność |
|---|---|---|---|
| LR | 0,1532 | 0,4613 | 75,8% |
| RF | 0,2244 | 0,7549 | 73,0% |
| XGB | 0,2186 | 0,7623 | 73,7% |
| MLP | 0,1677 | 0,4931 | 74,5% |
| powtórzona poprzednia etykieta | - | - | 86,1% |
| P(UP) przy znanej poprzedniej etykiecie | 0,1189 | 0,4004 | 86,1% |
| dotychczasowy udział klasy 1 | 0,2405 | 0,6741 | 60,4% |

**Modele bazowe nie pokonują żadnego z dwóch punktów odniesienia.** Najlepszy z nich, LR, ma Brier Score 0,1532 wobec 0,1189
i trafność 75,8% wobec 86,1%. Są natomiast lepsze od udziału klasy 1.

Najlepszy na walidacji był XGB, a w części ocenianej jest dopiero trzeci. Prawdopodobna przyczyna to niższe ceny: ich
średnia spadła z 0,0696 w okresie uczenia do 0,0417 w części ocenianej. Modele znają głównie wyższe ceny i zaniżają
prawdopodobieństwo UP. Tej przyczyny nie sprawdziliśmy osobnym eksperymentem.

### Metody fuzji

\* **Ustawienia z Elec2 wybrano i oceniono na tych samych paczkach 440-565, więc błędy strojonych metod są lekko zaniżone.**
Ustawienia z danych syntetycznych nie były dobierane na Elec2, dlatego są pokazane obok.

† Te metody uczą się raz, na paczkach 377-439, czyli na całej rozgrzewce i przed częścią ocenianą.

Zasadę wyboru ustawień opisuje [opis metody](METHOD.md#wybór-ustawień-do-porównań). „Oba” oznacza, że ustawienie
najdokładniejsze jest też najspokojniejsze. Różnica to Brier Score metody minus Brier Score stałego kroku, razy 1000 (minus:
mniejszy błąd). W nawiasie jest **przybliżony** przedział 95% z losowania bloków po 10 kolejnych paczek. Nie uwzględnia on
tego, że ustawienia wybrano na tych samych paczkach.

| Metoda | Ustawienie wybrane na | Ustawienie | Brier Score | Log Loss | Trafność | Ruch wag | Różnica x 1000 |
|---|---|---|---|---|---|---|---|
| stały krok | Elec2*, oba | krok 5%, okno 8 | 0,1318 | 0,4150 | 80,8% | 1,75 | punkt odniesienia |
| stały krok | syntetyczne, najdokładniejsze | krok 10%, okno 2 | 0,1344 | 0,4217 | 80,1% | 8,92 | 2,52 [0,92; 4,93] |
| stały krok | syntetyczne, najspokojniejsze | krok 10%, okno 8 | 0,1330 | 0,4179 | 80,7% | 3,40 | 1,12 [0,66; 1,88] |
| stacking† | Elec2*, najdokładniejsze | wejście logity, C 100 | 0,1251 | 0,3970 | 82,2% | - | -6,76 [-11,91; -3,65] |
| stacking† | syntetyczne, najdokładniejsze | wejście logity, C 0,01 | 0,1272 | 0,4040 | 81,5% | - | -4,59 [-7,49; -2,89] |
| ważenie według straty | Elec2*, najdokładniejsze | okno 16, potęga 20 | 0,1323 | 0,4160 | 80,5% | 3,73 | 0,47 [-0,59; 1,17] |
| ważenie według straty | syntetyczne, najdokładniejsze | okno 8, potęga 80 | 0,1331 | 0,4184 | 80,6% | 11,49 | 1,27 [0,05; 2,19] |
| DMA | Elec2*, najdokładniejsze | zapominanie 0,99, przełączanie nie | 0,1331 | 0,4185 | 80,6% | 8,33 | 1,25 [-0,16; 2,35] |
| DMA | Elec2*, najspokojniejsze | zapominanie 0,99, przełączanie tak | 0,1331 | 0,4185 | 80,6% | 8,20 | 1,25 [-0,16; 2,36] |
| DMA | syntetyczne, najdokładniejsze | zapominanie 0,9, przełączanie nie | 0,1333 | 0,4187 | 80,3% | 14,73 | 1,46 [0,11; 2,64] |
| DMA | syntetyczne, najspokojniejsze | zapominanie 0,99, przełączanie tak | 0,1331 | 0,4185 | 80,6% | 8,20 | 1,25 [-0,16; 2,36] |
| QP-Bayes | Elec2*, najdokładniejsze | r 0,0003, s0 0,01 | 0,1301 | 0,4111 | 80,9% | 5,19 | -1,70 [-2,61; -0,99] |
| QP-Bayes | Elec2*, najspokojniejsze | r 0,0001, s0 0,01 | 0,1303 | 0,4113 | 80,9% | 3,03 | -1,54 [-2,36; -0,96] |
| QP-Bayes | syntetyczne, najdokładniejsze | r 0,01, s0 0,1 | 0,1309 | 0,4141 | 80,4% | 22,56 | -0,90 [-2,01; 0,13] |
| QP-Bayes | syntetyczne, najspokojniejsze | r 0,003, s0 0,1 | 0,1305 | 0,4129 | 80,5% | 14,02 | -1,31 [-2,36; -0,37] |
| QP-Bayes, wagi nie widzą korekty | Elec2*, najdokładniejsze | r 0,01, s0 0,01 | 0,1320 | 0,4155 | 80,5% | 19,38 | 0,14 [-0,83; 1,05] |
| QP-Bayes, wagi nie widzą korekty | Elec2*, najspokojniejsze | r 0,01, s0 0,1 | 0,1320 | 0,4155 | 80,5% | 19,36 | 0,14 [-0,83; 1,05] |
| QP-Bayes, wagi nie widzą korekty | syntetyczne, oba | r 0,01, s0 0,1 | 0,1320 | 0,4155 | 80,5% | 19,36 | 0,14 [-0,83; 1,05] |
| BOA | Elec2*, oba | zapominanie 0,1, stały udział 0,02 | 0,1324 | 0,4166 | 80,5% | 14,34 | 0,54 [-0,39; 1,51] |
| BOA | syntetyczne, najdokładniejsze | zapominanie 0,05, stały udział 0,02 | 0,1327 | 0,4174 | 80,6% | 3,24 | 0,90 [0,04; 1,86] |
| BOA | syntetyczne, najspokojniejsze | zapominanie 0,05, stały udział 0 | 0,1332 | 0,4187 | 80,6% | 3,03 | 1,37 [0,38; 2,21] |
| równe wagi | bez strojenia | - | 0,1486 | 0,4569 | 77,5% | 0,00 | 16,76 [10,15; 27,81] |
| stałe zoptymalizowane wagi† | bez strojenia | - | 0,1335 | 0,4197 | 80,5% | 0,00 | 1,70 [0,44; 2,57] |
| LR | bez strojenia | - | 0,1335 | 0,4197 | 80,5% | 0,00 | 1,70 [0,44; 2,57] |
| RF | bez strojenia | - | 0,1969 | 0,5889 | 73,6% | 0,00 | 65,06 [51,90; 83,67] |
| XGB | bez strojenia | - | 0,1850 | 0,5536 | 73,3% | 0,00 | 53,13 [39,61; 74,28] |
| MLP | bez strojenia | - | 0,1308 | 0,4137 | 80,5% | 0,00 | -1,08 [-2,77; 0,35] |

**Margines $\delta$ (tymczasowy):** 2% zysku stałego kroku względem równych wag, czyli
$0{,}02 \cdot 0{,}016763 \approx 0{,}000335$. Ustawienia i $\delta$ policzono na pełnych liczbach, a nie na zaokrąglonych
wartościach z tabel.

**Brzegi siatek.** Na brzegu leży wybrany stały krok (najmniejszy krok i najdłuższe okno), stacking (`C` = 100) i DMA
(zapominanie 0,99). Lepsze ustawienie może więc leżeć poza siatką. Siatek nie rozszerzaliśmy.

### Odpowiedzi

**1. Czy modele bazowe są lepsze od powtarzania poprzedniej etykiety? Nie.** Nie pomaga nawet łączenie i korekta: najlepsza
metoda, stacking, ma Brier Score 0,1251 wobec 0,1189 i trafność 82,2% wobec 86,1%.

**2. Czy zmienianie wag pomaga? Wobec równych wag tak, wobec jednego dobrego modelu nie widać tego.**

- Stały krok ma błąd 0,1318, a równe wagi 0,1486. Przedział dla tej różnicy nie zawiera zera.
- Sam MLP z korektą ma 0,1308, czyli nie gorzej niż stały krok, i nie porusza wagami. Przedział zawiera zero. To, że
  najlepszy jest MLP, wiemy jednak dopiero po fakcie: walidacja wskazywała XGB, który z korektą ma 0,1850.
- Stałe zoptymalizowane wagi oddają wszystko LR i mają 0,1335.
- Spośród metod, które stale zmieniają wagi, najmniejszy błąd ma QP-Bayes widzący korektę: 0,1301.
- Najlepszy jest stacking, który uczy się tylko raz. Nie musi trzymać się wag nieujemnych o sumie 1.

Zmienianie wag chroni tu więc przed złym wyborem modelu, ale nie daje przewagi nad najlepszym z nich.

**3. Czy ustawienia z danych syntetycznych są tu dobre? Zależy od metody.** O ile większy jest błąd niż przy najlepszym
ustawieniu tej samej metody z Elec2:

| Metoda | Najdokładniejsze z syntetycznych | Najspokojniejsze z syntetycznych |
|---|---|---|
| stały krok | 7,5 $\delta$ | 3,3 $\delta$ |
| stacking | 6,5 $\delta$ | - |
| ważenie według straty | 2,4 $\delta$ | - |
| DMA | 0,6 $\delta$ | 0,0 $\delta$ |
| QP-Bayes | 2,4 $\delta$ | 1,2 $\delta$ |
| QP-Bayes, wagi nie widzą korekty | 0,0 $\delta$ | 0,0 $\delta$ |
| BOA | 1,1 $\delta$ | 2,5 $\delta$ |

- Dla DMA i drugiej wersji QP-Bayes przenoszą się dobrze.
- Stały krok woli na Elec2 dłuższe okno i mniejszy krok. Ustawienie najdokładniejsze na danych syntetycznych porusza tu
  wagami pięć razy mocniej (8,92 wobec 1,75) i ma większy błąd, a przedział dla różnicy nie zawiera zera.
- Każde z ustawień syntetycznych ma nadal dużo mniejszy błąd niż równe wagi (najwyżej 0,1344 wobec 0,1486).

### Co to znaczy dla bramki

- **Najspokojniejszy stały krok ma tu ruch wag 1,75**, więc bramka musiałaby zejść do 1,40.
- **Sam MLP spełnia na Elec2 warunki błędu i stabilności bez żadnej bramki**, bo jego wagi stoją. Wybraliśmy go po fakcie,
  ale pokazuje to, że te dwa warunki nie dowodzą dobrej adaptacji. Momentu zmiany na danych rzeczywistych nie znamy, więc
  warunku adaptacji nie da się tu sprawdzić.

### Co daje korekta

| Metoda | Korekta | Brier Score | Log Loss | Trafność | Ruch wag |
|---|---|---|---|---|---|
| równe wagi | nie | 0,1842 | 0,5424 | 74,0% | 0,00 |
| równe wagi | tak | 0,1486 | 0,4569 | 77,5% | 0,00 |
| stały krok 5%, okno 8 | nie | 0,1537 | 0,4623 | 75,8% | 0,96 |
| stały krok 5%, okno 8 | tak | 0,1318 | 0,4150 | 80,8% | 1,75 |

Inaczej niż w większości scenariuszy syntetycznych **korekta bardzo pomaga**: błąd równych wag spada o 19%, a stałego kroku
o 14%. Stały krok ma w obu wersjach to samo ustawienie.

Parametry stałego kroku w części ocenianej: $a$ od 0,74 do 3,30, $d$ od -0,23 do 3,98. Równych wag: $a$ od 0,86 do 2,27, $d$
od 0,03 do 3,67. Prawie zawsze $d > 0$, więc korekta podnosi zaniżone prognozy. Największe wartości $a$ i $d$ wypadają około
paczki 480.

### Autokorelacja prognoz

Korelacja prognoz modelu z jego prognozami sprzed 1 i 48 wierszy, w całym okresie strojenia:

| Model | Opóźnienie 1 | Opóźnienie 48 |
|---|---|---|
| LR | 0,88 | 0,58 |
| RF | 0,85 | 0,48 |
| XGB | 0,83 | 0,43 |
| MLP | 0,89 | 0,53 |

Sąsiednie prognozy są bardzo podobne, więc paczka 48 wierszy niesie dużo mniej informacji niż 48 niezależnych obserwacji.
Będzie to ważne przy sygnałach D i U.

## Jak to powtórzyć

```powershell
.venv\Scripts\python -m adaptive_fusion.elec2_data
.venv\Scripts\python -m adaptive_fusion.elec2_check
```

Drugie polecenie potrzebuje tabel z `comparison_check`. Tabele i cztery wykresy zapisuje w `results/elec2/`.

| Element | Miejsce | Testy |
|---|---|---|
| pobieranie, kontrola, kalendarz, wczytywanie | `elec2_data.py` | `tests/test_elec2_data.py` |
| cechy i punkty odniesienia | `elec2_features.py` | `tests/test_elec2_features.py`: wyciek przy opóźnieniu 0 i 2, ręczne przykłady |
| wybór ustawień | `setting_choice.py` | `tests/test_setting_choice.py` |
| sprawdzenie i wykresy | `elec2_check.py`, `elec2_figures.py` | `tests/test_elec2_check.py`: zmiana okresu testowego niczego nie zmienia |

## Źródła

- OpenML, zbiór 151 `electricity`, wersja 1. <https://www.openml.org/d/151>
- Žliobaitė, I. (2013). How good is the Electricity benchmark for evaluating concept drift adaptation. arXiv:1301.3524.
  <https://arxiv.org/abs/1301.3524>
