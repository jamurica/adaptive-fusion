# Zbiór Elec2

**Status: dane, cechy i modele bazowe gotowe i przetestowane. Metody fuzji sprawdzone tylko na okresie strojenia.**
Okres testowy (paczki 566-943) nie był używany poza kontrolą danych. Obu list cech, nowych siatek i nowej $\delta$ nie
potwierdziła jeszcze promotorka.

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

Poprzednia cena zdradza poprzednią etykietę i to jest dozwolone, więc wersja „relative” używa jej też wprost. Modele
bazowe prognozują pół godziny naprzód, a metody fuzji poznają etykiety raz dziennie, po całej paczce.

Gdy etykiety są opóźnione o $k$ paczek (`label_delay`), ceny, zapotrzebowanie i poprzednia etykieta są cofane o dalsze
$48k$ wierszy. Bez tego wyniki byłyby zbyt dobre. Na przykład przy $k = 2$ najnowszy dozwolony wiersz to $i - 97$.
Ostatnich $k$ paczek okresu uczenia nie używa wtedy ani uczenie, ani [wybór ustawień
modeli](METHOD.md#opóźnione-etykiety-a-okres-uczenia).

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

Trzeci to [prognoza bez modelu](METHOD.md#dodatki-do-opisu-wyników-na-danych-rzeczywistych): **udział UP w ostatnich 12 paczkach**. Dodano ją po obejrzeniu
wyników strojenia, a przed użyciem danych testowych.

## Wyniki na okresie strojenia

Prawdziwe prawdopodobieństwa nie są tu znane. Główną miarą jest więc Brier Score, a dodatkowymi Log Loss i trafność przy
progu 0,5. Wszystkie liczby dotyczą paczek 440-565.

**To jeden krótki okres jednego zbioru, więc wnioski są wstępne.**

### Modele bazowe

Siatki i sposób wyboru są takie same dla obu wersji: najmniejszy Log Loss na paczkach 283-376, osobno dla każdej wersji.

| Model | „relative” | „levels” |
|---|---|---|
| LR | `C` = 0,01 | `C` = 10 |
| RF | `min_samples_leaf` = 20, `max_features` = `sqrt` | `min_samples_leaf` = 20, wszystkie cechy |
| XGB | `max_depth` = 4, 100 drzew | `max_depth` = 4, 300 drzew |
| MLP | 32 neurony, `alpha` = 0,01 | 32 neurony, `alpha` = 1 |

Każdy model ma co najmniej jedną wartość na brzegu siatki. Siatek modeli bazowych nie rozszerzaliśmy.

| Prognoza bez korekty | Brier Score | Log Loss | Trafność |
|---|---|---|---|
| LR, „relative” | 0,1090 | 0,3617 | 86,11% |
| RF, „relative” | 0,0981 | 0,3235 | 86,49% |
| XGB, „relative” | 0,0992 | 0,3277 | 86,28% |
| MLP, „relative” | 0,1002 | 0,3299 | 86,59% |
| LR, „levels” | 0,1532 | 0,4613 | 75,84% |
| RF, „levels” | 0,2244 | 0,7549 | 73,02% |
| XGB, „levels” | 0,2186 | 0,7623 | 73,66% |
| MLP, „levels” | 0,1677 | 0,4931 | 74,49% |
| powtórzona poprzednia etykieta | - | - | 86,13% |
| P(UP) przy znanej poprzedniej etykiecie | 0,1189 | 0,4004 | 86,13% |
| dotychczasowy udział klasy 1 | 0,2405 | 0,6741 | 60,43% |
| udział klasy 1 w ostatnich 12 paczkach | 0,2415 | - | - |

- **„relative”: wszystkie modele mają mniejszy błąd niż P(UP) przy znanej poprzedniej etykiecie.** Trafność jest prawie taka
  sama jak przy powtarzaniu etykiety: RF, XGB i MLP są lepsze najwyżej o 0,5 punktu procentowego, a LR minimalnie gorsza. Zysk
  polega więc na lepszych prawdopodobieństwach, a nie na częstszym trafianiu.
- **„levels”: żaden model nie pokonuje żadnego z dwóch punktów odniesienia, które znają poprzednią etykietę.** To te same liczby co w pierwszym sprawdzeniu.

**Dwa różne pojedyncze modele.** Nie wolno ich mylić, bo tylko pierwszy można było wybrać uczciwie:

| Wersja | Wybrany z góry (Log Loss na paczkach 283-376) | Najlepszy po fakcie (Brier Score z korektą na paczkach 440-565) |
|---|---|---|
| „relative” | XGB: 0,0989 | RF: 0,0977 |
| „levels” | XGB: 0,1850 | MLP: 0,1308 |

### Metody fuzji

\* **Ustawienia z Elec2 wybrano i oceniono na tych samych paczkach 440-565, więc błędy strojonych metod są lekko zaniżone.**
Ustawienia z danych syntetycznych nie były dobierane na Elec2, dlatego są pokazane obok.

† Te metody uczą się raz, na paczkach 377-439, czyli na całej rozgrzewce i przed częścią ocenianą.

Zasadę wyboru ustawień opisuje [opis metody](METHOD.md#wybór-ustawień-do-porównań), a siatki [ta część](METHOD.md#siatki-po-24-ustawienia).
„Oba” oznacza, że ustawienie najdokładniejsze jest też najspokojniejsze. Różnica to Brier Score metody minus Brier Score
najdokładniejszego stałego kroku, razy 1000 (minus: mniejszy błąd). W nawiasie jest **przybliżony** przedział 95% z losowania
bloków po 10 kolejnych paczek. Nie uwzględnia on tego, że ustawienia wybrano na tych samych paczkach.

**Wersja „relative”:**

| Metoda | Ustawienie wybrane na | Ustawienie | Brier Score | Log Loss | Trafność | Ruch wag | Różnica x 1000 |
|---|---|---|---|---|---|---|---|
| stały krok | Elec2*, oba | krok 1%, okno 32 | 0,0975 | 0,3183 | 86,8% | 0,31 | punkt odniesienia |
| stały krok | syntetyczne, najdokładniejsze | krok 10%, okno 2 | 0,0977 | 0,3186 | 86,7% | 11,37 | 0,20 [-0,17; 0,55] |
| stały krok | syntetyczne, najspokojniejsze | krok 10%, okno 8 | 0,0977 | 0,3187 | 86,8% | 4,55 | 0,18 [-0,17; 0,62] |
| stacking† | Elec2*, najdokładniejsze | wejście logity, C 1000000 | 0,0969 | 0,3171 | 86,9% | - | -0,57 [-1,09; -0,15] |
| stacking† | syntetyczne, najdokładniejsze | wejście logity, C 0,01 | 0,0975 | 0,3185 | 86,7% | - | 0,01 [-0,07; 0,08] |
| ważenie według straty | Elec2*, najdokładniejsze | okno 16, potęga 40 | 0,0975 | 0,3184 | 86,7% | 9,06 | 0,05 [-0,21; 0,29] |
| ważenie według straty | syntetyczne, najdokładniejsze | okno 8, potęga 80 | 0,0980 | 0,3194 | 86,7% | 26,05 | 0,47 [-0,25; 1,23] |
| DMA | Elec2*, najdokładniejsze | zapominanie 0,7, przełączanie nie | 0,0975 | 0,3183 | 86,7% | 23,94 | 0,04 [-0,43; 0,43] |
| DMA | Elec2*, najspokojniejsze | zapominanie 0,9, przełączanie nie | 0,0977 | 0,3188 | 86,7% | 18,90 | 0,21 [-0,31; 0,80] |
| DMA | syntetyczne, najdokładniejsze | zapominanie 0,9, przełączanie nie | 0,0977 | 0,3188 | 86,7% | 18,90 | 0,21 [-0,31; 0,80] |
| DMA | syntetyczne, najspokojniejsze | zapominanie 1, przełączanie nie | 0,0978 | 0,3198 | 86,7% | 8,00 | 0,35 [-0,32; 1,09] |
| QP-Bayes | Elec2*, najdokładniejsze | r 0, s0 0,1 | 0,0974 | 0,3179 | 86,7% | 1,82 | -0,08 [-0,19; 0,04] |
| QP-Bayes | Elec2*, najspokojniejsze | r 0, s0 0,01 | 0,0975 | 0,3182 | 86,7% | 0,70 | -0,01 [-0,05; 0,03] |
| QP-Bayes | syntetyczne, najdokładniejsze | r 0,01, s0 0,1 | 0,0975 | 0,3181 | 86,7% | 13,31 | 0,01 [-0,42; 0,44] |
| QP-Bayes | syntetyczne, najspokojniejsze | r 0,003, s0 0,1 | 0,0975 | 0,3181 | 86,8% | 7,95 | -0,02 [-0,33; 0,34] |
| QP-Bayes, wagi nie widzą korekty | Elec2*, najdokładniejsze | r 0, s0 0,1 | 0,0974 | 0,3180 | 86,7% | 1,86 | -0,07 [-0,17; 0,04] |
| QP-Bayes, wagi nie widzą korekty | Elec2*, najspokojniejsze | r 0, s0 0,01 | 0,0975 | 0,3182 | 86,7% | 0,69 | 0,00 [-0,04; 0,03] |
| QP-Bayes, wagi nie widzą korekty | syntetyczne, oba | r 0,01, s0 0,1 | 0,0975 | 0,3183 | 86,8% | 14,09 | 0,05 [-0,38; 0,48] |
| BOA | Elec2*, najdokładniejsze | zapominanie 0, stały udział 0 | 0,0975 | 0,3183 | 86,8% | 5,68 | 0,04 [-0,24; 0,31] |
| BOA | Elec2*, najspokojniejsze | zapominanie 0, stały udział 0,02 | 0,0975 | 0,3183 | 86,8% | 5,40 | 0,05 [-0,23; 0,32] |
| BOA | syntetyczne, najdokładniejsze | zapominanie 0,05, stały udział 0,02 | 0,0976 | 0,3183 | 86,7% | 9,67 | 0,10 [-0,29; 0,48] |
| BOA | syntetyczne, najspokojniejsze | zapominanie 0,05, stały udział 0 | 0,0976 | 0,3183 | 86,7% | 9,87 | 0,10 [-0,30; 0,48] |
| równe wagi | bez strojenia | - | 0,0989 | 0,3232 | 86,7% | 0,00 | 1,42 [1,04; 1,89] |
| stałe zoptymalizowane wagi† | bez strojenia | - | 0,0974 | 0,3180 | 86,7% | 0,00 | -0,07 [-0,33; 0,16] |
| LR | bez strojenia | - | 0,1082 | 0,3571 | 86,1% | 0,00 | 10,68 [9,01; 12,89] |
| RF (najlepszy po fakcie) | bez strojenia | - | 0,0977 | 0,3193 | 86,7% | 0,00 | 0,16 [-0,48; 0,79] |
| XGB (wybrany z góry) | bez strojenia | - | 0,0989 | 0,3230 | 86,4% | 0,00 | 1,43 [0,49; 2,50] |
| MLP | bez strojenia | - | 0,1004 | 0,3294 | 86,7% | 0,00 | 2,88 [1,20; 4,68] |

**Wersja „levels”:**

| Metoda | Ustawienie wybrane na | Ustawienie | Brier Score | Log Loss | Trafność | Ruch wag | Różnica x 1000 |
|---|---|---|---|---|---|---|---|
| stały krok | Elec2*, najdokładniejsze | krok 1%, okno 8 | 0,1306 | 0,4119 | 80,8% | 0,43 | punkt odniesienia |
| stały krok | Elec2*, najspokojniejsze | krok 1%, okno 32 | 0,1306 | 0,4119 | 80,9% | 0,29 | 0,02 [-0,29; 0,17] |
| stały krok | syntetyczne, najdokładniejsze | krok 10%, okno 2 | 0,1344 | 0,4217 | 80,1% | 8,92 | 3,79 [1,92; 6,92] |
| stały krok | syntetyczne, najspokojniejsze | krok 10%, okno 8 | 0,1330 | 0,4179 | 80,7% | 3,40 | 2,40 [1,58; 3,92] |
| stacking† | Elec2*, najdokładniejsze | wejście logity, C 1000000 | 0,1251 | 0,3970 | 82,2% | - | -5,49 [-10,19; -2,51] |
| stacking† | syntetyczne, najdokładniejsze | wejście logity, C 0,01 | 0,1272 | 0,4040 | 81,5% | - | -3,32 [-5,75; -1,80] |
| ważenie według straty | Elec2*, najdokładniejsze | okno 32, potęga 10 | 0,1320 | 0,4153 | 80,5% | 1,73 | 1,41 [0,66; 2,71] |
| ważenie według straty | syntetyczne, najdokładniejsze | okno 8, potęga 80 | 0,1331 | 0,4184 | 80,6% | 11,49 | 2,55 [1,59; 3,62] |
| DMA | Elec2*, oba | zapominanie 1, przełączanie nie | 0,1331 | 0,4185 | 80,6% | 7,79 | 2,52 [1,56; 3,58] |
| DMA | syntetyczne, najdokładniejsze | zapominanie 0,9, przełączanie nie | 0,1333 | 0,4187 | 80,3% | 14,73 | 2,74 [1,68; 3,99] |
| DMA | syntetyczne, najspokojniejsze | zapominanie 1, przełączanie nie | 0,1331 | 0,4185 | 80,6% | 7,79 | 2,52 [1,56; 3,58] |
| QP-Bayes | Elec2*, najdokładniejsze | r 0,0003, s0 0,01 | 0,1301 | 0,4111 | 80,9% | 5,19 | -0,43 [-1,01; 0,28] |
| QP-Bayes | Elec2*, najspokojniejsze | r 0,00003, s0 0,01 | 0,1306 | 0,4118 | 80,8% | 1,93 | -0,01 [-0,26; 0,34] |
| QP-Bayes | syntetyczne, najdokładniejsze | r 0,01, s0 0,1 | 0,1309 | 0,4141 | 80,4% | 22,56 | 0,37 [-0,61; 1,67] |
| QP-Bayes | syntetyczne, najspokojniejsze | r 0,003, s0 0,1 | 0,1305 | 0,4129 | 80,5% | 14,02 | -0,04 [-0,92; 1,10] |
| QP-Bayes, wagi nie widzą korekty | Elec2*, najdokładniejsze | r 0,01, s0 0,01 | 0,1320 | 0,4155 | 80,5% | 19,38 | 1,41 [0,68; 2,49] |
| QP-Bayes, wagi nie widzą korekty | Elec2*, najspokojniejsze | r 0,01, s0 0,1 | 0,1320 | 0,4155 | 80,5% | 19,36 | 1,41 [0,68; 2,50] |
| QP-Bayes, wagi nie widzą korekty | syntetyczne, oba | r 0,01, s0 0,1 | 0,1320 | 0,4155 | 80,5% | 19,36 | 1,41 [0,68; 2,50] |
| BOA | Elec2*, najdokładniejsze | zapominanie 0,15, stały udział 0,02 | 0,1323 | 0,4165 | 80,4% | 16,75 | 1,70 [0,67; 3,15] |
| BOA | Elec2*, najspokojniejsze | zapominanie 0,1, stały udział 0,02 | 0,1324 | 0,4166 | 80,5% | 14,34 | 1,82 [0,80; 3,28] |
| BOA | syntetyczne, najdokładniejsze | zapominanie 0,05, stały udział 0,02 | 0,1327 | 0,4174 | 80,6% | 3,24 | 2,18 [1,46; 3,45] |
| BOA | syntetyczne, najspokojniejsze | zapominanie 0,05, stały udział 0 | 0,1332 | 0,4187 | 80,6% | 3,03 | 2,65 [1,94; 3,76] |
| równe wagi | bez strojenia | - | 0,1486 | 0,4569 | 77,5% | 0,00 | 18,04 [11,42; 29,25] |
| stałe zoptymalizowane wagi† | bez strojenia | - | 0,1335 | 0,4197 | 80,5% | 0,00 | 2,98 [2,06; 4,02] |
| LR | bez strojenia | - | 0,1335 | 0,4197 | 80,5% | 0,00 | 2,98 [2,06; 4,02] |
| RF | bez strojenia | - | 0,1969 | 0,5889 | 73,6% | 0,00 | 66,34 [53,06; 85,28] |
| XGB (wybrany z góry) | bez strojenia | - | 0,1850 | 0,5536 | 73,3% | 0,00 | 54,40 [40,79; 75,79] |
| MLP (najlepszy po fakcie) | bez strojenia | - | 0,1308 | 0,4137 | 80,5% | 0,00 | 0,20 [-1,24; 1,71] |

**Margines $\delta$ (tymczasowy)** to większa z dwóch liczb. W obu wersjach zdecydowała druga:

| Wersja | 2% zysku stałego kroku względem równych wag | 0,3% błędu równych wag | $\delta$ |
|---|---|---|---|
| „relative” | 0,0000285 | 0,0002967 | 0,0002967 |
| „levels” | 0,0003608 | 0,0004458 | 0,0004458 |

W pierwszym sprawdzeniu, z samą regułą 2%, $\delta$ dla „levels” wynosiła 0,0003353. Ustawienia i $\delta$ policzono na pełnych
liczbach, a nie na zaokrąglonych wartościach z tabel.

**Brzegi siatek.** Na brzegu znowu leżą: stały krok (krok 1% w obu wersjach, okno 32 w obu ustawieniach dla „relative”
i w najspokojniejszym dla „levels”), stacking (`C` = 1 000 000 w obu wersjach) i ważenie według straty dla „levels” (okno 32,
potęga 10). Zgodnie z [zasadą](METHOD.md#siatki-po-24-ustawienia) siatek już nie poszerzamy. Wszystkie dopasowania stackingu
się zbiegły.

### Stare i nowe ustawienia, „levels”

Błąd zmienił się najwyżej o około 1%, ale stały krok jest teraz dużo spokojniejszy:

| Metoda | Wybór | Stare ustawienie | Brier Score | Ruch wag | Nowe ustawienie | Brier Score | Ruch wag |
|---|---|---|---|---|---|---|---|
| stały krok | najdokładniejsze | krok 5%, okno 8 | 0,1318 | 1,75 | krok 1%, okno 8 | 0,1306 | 0,43 |
| stały krok | najspokojniejsze | krok 5%, okno 8 | 0,1318 | 1,75 | krok 1%, okno 32 | 0,1306 | 0,29 |
| stacking | najdokładniejsze | wejście logity, C 100 | 0,1251 | - | wejście logity, C 1000000 | 0,1251 | - |
| ważenie według straty | najdokładniejsze | okno 16, potęga 20 | 0,1323 | 3,73 | okno 32, potęga 10 | 0,1320 | 1,73 |
| DMA | najdokładniejsze | zapominanie 0,99, przełączanie nie | 0,1331 | 8,33 | zapominanie 1, przełączanie nie | 0,1331 | 7,79 |
| DMA | najspokojniejsze | zapominanie 0,99, przełączanie tak | 0,1331 | 8,20 | zapominanie 1, przełączanie nie | 0,1331 | 7,79 |
| QP-Bayes | najdokładniejsze | r 0,0003, s0 0,01 | 0,1301 | 5,19 | r 0,0003, s0 0,01 | 0,1301 | 5,19 |
| QP-Bayes | najspokojniejsze | r 0,0001, s0 0,01 | 0,1303 | 3,03 | r 0,00003, s0 0,01 | 0,1306 | 1,93 |
| QP-Bayes, wagi nie widzą korekty | najdokładniejsze | r 0,01, s0 0,01 | 0,1320 | 19,38 | r 0,01, s0 0,01 | 0,1320 | 19,38 |
| QP-Bayes, wagi nie widzą korekty | najspokojniejsze | r 0,01, s0 0,1 | 0,1320 | 19,36 | r 0,01, s0 0,1 | 0,1320 | 19,36 |
| BOA | najdokładniejsze | zapominanie 0,1, stały udział 0,02 | 0,1324 | 14,34 | zapominanie 0,15, stały udział 0,02 | 0,1323 | 16,75 |
| BOA | najspokojniejsze | zapominanie 0,1, stały udział 0,02 | 0,1324 | 14,34 | zapominanie 0,1, stały udział 0,02 | 0,1324 | 14,34 |

### Odpowiedzi

**1. Czy modele bazowe są lepsze od powtarzania poprzedniej etykiety?**

- **„relative”: tak pod względem Brier Score** (0,0981-0,1090 wobec 0,1189). Trafność jest prawie równa (86,11-86,59% wobec
  86,13%).
- **„levels”: nie.** Nie pomaga nawet łączenie i korekta: najlepsza metoda, stacking, ma Brier Score 0,1251 i trafność 82,2%.

**2. Czy zmienianie wag było potrzebne?** Według [zasady](METHOD.md#kiedy-zmienianie-wag-było-potrzebne) najlepszy stały krok musi
być wyraźnie lepszy i od stałych zoptymalizowanych wag, i od równych wag. Różnice to błąd stałego kroku minus błąd drugiej
metody, x 1000:

| Wersja | Stały krok | Stałe zoptymalizowane wagi | Różnica | Równe wagi | Różnica | Nowa zasada | Starsza zasada |
|---|---|---|---|---|---|---|---|
| „relative” | 0,0975 | 0,0974 | 0,07 [-0,16; 0,33] | 0,0989 | -1,42 [-1,89; -1,04] | nie wykazano | nie wykazano |
| „levels” | 0,1306 | 0,1335 | -2,98 [-4,02; -2,06] | 0,1486 | -18,04 [-29,25; -11,42] | **tak** | tak |

Starsza zasada nie wymagała porównania z równymi wagami. Zaostrzono ją po obejrzeniu wyników NBA, ale przed użyciem danych testowych.
Na Elec2 obie dają te same odpowiedzi. Tabela dotyczy ziarna 42, a wspólny werdykt z 10 ziaren, taki sam, jest
[niżej](#odporność-na-ziarno-modeli-bazowych).

- **„relative”.** Najlepszy stały krok prawie nie porusza wagami (ruch 0,31), a QP-Bayes i BOA wybrały brak zmian najlepszych
  wag ($r = 0$) i brak zapominania ($\xi = 0$). Dla prawie wszystkich metod fuzji przedział różnicy względem stałego kroku
  zawiera zero. Wyraźnie lepszy jest tylko stacking, a wyraźnie gorsze są równe wagi, LR, XGB i MLP. Przewaga stackingu zależy
  jednak od [ziarna modeli bazowych](#odporność-na-ziarno-modeli-bazowych).
- **„levels”.** Zmienianie wag pomaga, ale powolne: krok 1% i ruch wag 0,43. Stałe zoptymalizowane wagi oddają wszystko LR,
  a stały krok po rozgrzewce trzyma mieszankę głównie LR i MLP. Ile z przewagi dają dalsze zmiany, a ile lepsza mieszanka na końcu
  rozgrzewki, pokazuje [zatrzymany stały krok](#zatrzymany-stały-krok).
- Najlepszy stały krok wybrano spośród 24 ustawień na tych samych paczkach, co mu lekko sprzyja. Odpowiedź „tak” dla „levels”
  jest przez to trochę zbyt łatwa, a odpowiedź „nie” dla „relative” tym mocniejsza.
- Na „levels” sam MLP jest prawie tak samo dobry jak stały krok (0,1308 wobec 0,1306), ale wiemy to dopiero po fakcie. Model
  wybrany z góry, XGB, ma 0,1850. Zmienianie wag chroni tu przed złym wyborem modelu.

**3. Czy ustawienia z danych syntetycznych są tu dobre?** O ile większy jest błąd niż przy najlepszym ustawieniu tej samej metody
z Elec2:

| Metoda | „relative”, najdokładniejsze | „relative”, najspokojniejsze | „levels”, najdokładniejsze | „levels”, najspokojniejsze |
|---|---|---|---|---|
| stały krok | 0,7 $\delta$ | 0,6 $\delta$ | 8,5 $\delta$ | 5,4 $\delta$ |
| stacking | 1,9 $\delta$ | - | 4,9 $\delta$ | - |
| ważenie według straty | 1,4 $\delta$ | - | 2,6 $\delta$ | - |
| DMA | 0,6 $\delta$ | 1,0 $\delta$ | 0,5 $\delta$ | 0,0 $\delta$ |
| QP-Bayes | 0,3 $\delta$ | 0,2 $\delta$ | 1,8 $\delta$ | 0,9 $\delta$ |
| QP-Bayes, wagi nie widzą korekty | 0,4 $\delta$ | 0,4 $\delta$ | 0,0 $\delta$ | 0,0 $\delta$ |
| BOA | 0,2 $\delta$ | 0,2 $\delta$ | 1,1 $\delta$ | 2,1 $\delta$ |

- Na „relative” prawie wszystkie mieszczą się w granicy 1 $\delta$. Wyjątki to stacking i ważenie według straty.
- Na „levels” najgorzej przenosi się stały krok: ustawienie z danych syntetycznych porusza wagami około 20 razy mocniej niż najlepsze
  (8,92 wobec 0,43) i ma większy błąd, a przedział dla różnicy nie zawiera zera.

### Odporność na ziarno modeli bazowych

**Status: sprawdzone na okresie strojenia, po głównych wynikach.** To sprawdzenie odporności. Główne wyniki, ustawienia
i $\delta$ zostają bez zmian, a najlepszego ziarna nie wybieramy.

Random Forest i MLP korzystają z liczb losowych, więc inne ziarno daje trochę inne prognozy. LR i XGB w naszych ustawieniach
nie losują niczego. Wszystkie wyniki powyżej pochodzą z jednego ziarna, 42. Tu powtarzamy je dla ziaren 42-51 w dwóch wariantach:

- **A: ustawienia modeli jak dziś.** Zmieniają się tylko liczby losowe.
- **B: ustawienia modeli wybrane od nowa.** Dla każdego ziarna walidacja jeszcze raz wybiera ustawienia modeli.

W obu wariantach ustawienia metod fuzji, $\delta$ i losowane bloki paczek są takie jak w głównym sprawdzeniu. Ziarno 42 daje
dokładnie główne wyniki. Tabele pokazują ustawienia najdokładniejsze na Elec2. Błąd to Brier Score. Odchylenie to odchylenie
standardowe między ziarnami, x 1000. Różnica to błąd metody minus błąd stałego kroku na tym samym ziarnie, x 1000: średnia
± odchylenie. W nawiasach odchylenia są podzielone przez $\delta$. „Lepsza w” to liczba ziaren, w których metoda ma mniejszy
błąd niż stały krok.

**Wersja „relative”** ($\delta$ = 0,0002967):

| Metoda i ustawienie | A: średni błąd | A: odchylenie | A: różnica | A: lepsza w | B: średni błąd | B: odchylenie | B: różnica | B: lepsza w |
|---|---|---|---|---|---|---|---|---|
| stały krok 1%, okno 32 | 0,0976 | 0,18 (0,6 $\delta$) | - | - | 0,0979 | 0,15 (0,5 $\delta$) | - | - |
| stacking: wejście logity, C 1000000 | 0,0972 | 0,26 (0,9 $\delta$) | -0,43 ± 0,10 (0,3 $\delta$) | 10 z 10 | 0,0979 | 0,46 (1,6 $\delta$) | 0,06 ± 0,37 (1,2 $\delta$) | 4 z 10 |
| ważenie według straty: okno 16, potęga 40 | 0,0977 | 0,13 (0,4 $\delta$) | 0,13 ± 0,10 (0,3 $\delta$) | 0 z 10 | 0,0980 | 0,18 (0,6 $\delta$) | 0,11 ± 0,05 (0,2 $\delta$) | 0 z 10 |
| DMA: zapominanie 0,7, przełączanie nie | 0,0977 | 0,17 (0,6 $\delta$) | 0,12 ± 0,08 (0,3 $\delta$) | 1 z 10 | 0,0981 | 0,22 (0,7 $\delta$) | 0,17 ± 0,12 (0,4 $\delta$) | 2 z 10 |
| QP-Bayes: r 0, s0 0,1 | 0,0976 | 0,17 (0,6 $\delta$) | -0,05 ± 0,03 (0,1 $\delta$) | 9 z 10 | 0,0978 | 0,16 (0,5 $\delta$) | -0,06 ± 0,03 (0,1 $\delta$) | 10 z 10 |
| QP-Bayes, wagi nie widzą korekty: r 0, s0 0,1 | 0,0976 | 0,17 (0,6 $\delta$) | -0,04 ± 0,03 (0,1 $\delta$) | 9 z 10 | 0,0978 | 0,16 (0,5 $\delta$) | -0,05 ± 0,03 (0,1 $\delta$) | 10 z 10 |
| BOA: zapominanie 0, stały udział 0 | 0,0977 | 0,13 (0,5 $\delta$) | 0,04 ± 0,07 (0,2 $\delta$) | 3 z 10 | 0,0978 | 0,11 (0,4 $\delta$) | -0,09 ± 0,06 (0,2 $\delta$) | 9 z 10 |
| równe wagi | 0,0990 | 0,16 (0,6 $\delta$) | 1,38 ± 0,04 (0,1 $\delta$) | 0 z 10 | 0,1002 | 0,63 (2,1 $\delta$) | 2,28 ± 0,53 (1,8 $\delta$) | 0 z 10 |
| stałe zoptymalizowane wagi | 0,0976 | 0,17 (0,6 $\delta$) | -0,04 ± 0,05 (0,2 $\delta$) | 8 z 10 | 0,0978 | 0,16 (0,6 $\delta$) | -0,05 ± 0,04 (0,1 $\delta$) | 10 z 10 |
| LR | 0,1082 | 0,00 (0,0 $\delta$) | 10,55 ± 0,18 (0,6 $\delta$) | 0 z 10 | 0,1082 | 0,00 (0,0 $\delta$) | 10,28 ± 0,15 (0,5 $\delta$) | 0 z 10 |
| RF | 0,0978 | 0,08 (0,3 $\delta$) | 0,20 ± 0,17 (0,6 $\delta$) | 1 z 10 | 0,0978 | 0,08 (0,3 $\delta$) | -0,08 ± 0,10 (0,3 $\delta$) | 9 z 10 |
| XGB | 0,0989 | 0,00 (0,0 $\delta$) | 1,30 ± 0,18 (0,6 $\delta$) | 0 z 10 | 0,0989 | 0,00 (0,0 $\delta$) | 1,03 ± 0,15 (0,5 $\delta$) | 0 z 10 |
| MLP | 0,1006 | 0,66 (2,2 $\delta$) | 2,95 ± 0,49 (1,7 $\delta$) | 0 z 10 | 0,1039 | 1,73 (5,8 $\delta$) | 5,98 ± 1,63 (5,5 $\delta$) | 0 z 10 |

**Wersja „levels”** ($\delta$ = 0,0004458):

| Metoda i ustawienie | A: średni błąd | A: odchylenie | A: różnica | A: lepsza w | B: średni błąd | B: odchylenie | B: różnica | B: lepsza w |
|---|---|---|---|---|---|---|---|---|
| stały krok 1%, okno 8 | 0,1304 | 0,84 (1,9 $\delta$) | - | - | 0,1304 | 1,53 (3,4 $\delta$) | - | - |
| stacking: wejście logity, C 1000000 | 0,1251 | 2,02 (4,5 $\delta$) | -5,31 ± 1,25 (2,8 $\delta$) | 10 z 10 | 0,1265 | 2,15 (4,8 $\delta$) | -3,84 ± 1,34 (3,0 $\delta$) | 10 z 10 |
| ważenie według straty: okno 32, potęga 10 | 0,1318 | 0,76 (1,7 $\delta$) | 1,33 ± 0,17 (0,4 $\delta$) | 0 z 10 | 0,1317 | 1,32 (3,0 $\delta$) | 1,36 ± 0,58 (1,3 $\delta$) | 0 z 10 |
| DMA: zapominanie 1, przełączanie nie | 0,1330 | 0,35 (0,8 $\delta$) | 2,52 ± 0,56 (1,3 $\delta$) | 0 z 10 | 0,1333 | 0,73 (1,6 $\delta$) | 2,97 ± 1,48 (3,3 $\delta$) | 0 z 10 |
| QP-Bayes: r 0,0003, s0 0,01 | 0,1299 | 1,27 (2,9 $\delta$) | -0,54 ± 0,45 (1,0 $\delta$) | 9 z 10 | 0,1302 | 1,77 (4,0 $\delta$) | -0,17 ± 0,47 (1,1 $\delta$) | 6 z 10 |
| QP-Bayes, wagi nie widzą korekty: r 0,01, s0 0,01 | 0,1313 | 1,69 (3,8 $\delta$) | 0,84 ± 0,93 (2,1 $\delta$) | 2 z 10 | 0,1318 | 1,86 (4,2 $\delta$) | 1,45 ± 0,90 (2,0 $\delta$) | 1 z 10 |
| BOA: zapominanie 0,15, stały udział 0,02 | 0,1321 | 1,28 (2,9 $\delta$) | 1,65 ± 0,54 (1,2 $\delta$) | 0 z 10 | 0,1329 | 1,72 (3,9 $\delta$) | 2,51 ± 0,97 (2,2 $\delta$) | 0 z 10 |
| równe wagi | 0,1488 | 0,97 (2,2 $\delta$) | 18,32 ± 0,30 (0,7 $\delta$) | 0 z 10 | 0,1490 | 2,01 (4,5 $\delta$) | 18,60 ± 1,41 (3,2 $\delta$) | 0 z 10 |
| stałe zoptymalizowane wagi | 0,1335 | 0,00 (0,0 $\delta$) | 3,10 ± 0,84 (1,9 $\delta$) | 0 z 10 | 0,1337 | 0,63 (1,4 $\delta$) | 3,36 ± 1,79 (4,0 $\delta$) | 0 z 10 |
| LR | 0,1335 | 0,00 (0,0 $\delta$) | 3,10 ± 0,84 (1,9 $\delta$) | 0 z 10 | 0,1335 | 0,00 (0,0 $\delta$) | 3,16 ± 1,53 (3,4 $\delta$) | 0 z 10 |
| RF | 0,1969 | 0,94 (2,1 $\delta$) | 66,47 ± 1,13 (2,5 $\delta$) | 0 z 10 | 0,1969 | 0,94 (2,1 $\delta$) | 66,54 ± 1,48 (3,3 $\delta$) | 0 z 10 |
| XGB | 0,1850 | 0,00 (0,0 $\delta$) | 54,53 ± 0,84 (1,9 $\delta$) | 0 z 10 | 0,1850 | 0,00 (0,0 $\delta$) | 54,59 ± 1,53 (3,4 $\delta$) | 0 z 10 |
| MLP | 0,1307 | 2,45 (5,5 $\delta$) | 0,24 ± 1,64 (3,7 $\delta$) | 4 z 10 | 0,1370 | 5,94 (13,3 $\delta$) | 6,64 ± 6,28 (14,1 $\delta$) | 1 z 10 |

**Czy zmienianie wag było potrzebne?** Liczba ziaren z taką samą odpowiedzią jak dziś. [Nowa i starsza
zasada](METHOD.md#kiedy-zmienianie-wag-było-potrzebne) dają w każdym ziarnie to samo:

| Wersja | Zasada | Odpowiedź dziś | A | B | B, gdy stały krok też wybieramy od nowa |
|---|---|---|---|---|---|
| „relative” | nowa | nie | 10 z 10 | 10 z 10 | 10 z 10 |
| „relative” | starsza | nie | 10 z 10 | 10 z 10 | 10 z 10 |
| „levels” | nowa | tak | 10 z 10 | **9 z 10** | 10 z 10 |
| „levels” | starsza | tak | 10 z 10 | **9 z 10** | 10 z 10 |

Wyjątek to ziarno 44 na „levels”: przewaga stałego kroku nad stałymi zoptymalizowanymi wagami wynosi tam 0,80 tysięcznych, a jej
przedział zawiera zero.

**Jeden werdykt z 10 ziaren.** Według [zasady](METHOD.md#kiedy-zmienianie-wag-było-potrzebne) decyduje wspólny przedział. Ustawienia modeli
i najlepszy stały krok są wybrane od nowa dla każdego ziarna. Różnice x 1000, bloki po 10 paczek:

| Wersja | Ze stałymi zoptymalizowanymi wagami | Z równymi wagami | Nowa zasada | Starsza zasada |
|---|---|---|---|---|
| „relative” | 0,01 [-0,06; 0,10] | -2,32 [-3,11; -1,69] | nie wykazano, że zmienianie wag było potrzebne | nie wykazano |
| „levels” | -3,45 [-5,38; -2,16] | -18,69 [-30,29; -11,89] | **tak** | tak |

Zysk na „levels” jest dużo większy od $\delta$ (0,45 tysięcznych), więc nie jest pomijalny. „Tak” nie mówi jednak, skąd jest zysk.
Opisuje to następna część.

#### Zatrzymany stały krok

[Zatrzymany stały krok](METHOD.md#dodatki-do-opisu-wyników-na-danych-rzeczywistych) zmienia wagi tylko do końca rozgrzewki, a jego korekta działa dalej. **To tylko opis,
nie część zasady.** Dodano go po obejrzeniu wyników strojenia, a przed użyciem danych testowych. Różnice błędu x 1000, wariant B, stały
krok wybrany od nowa dla każdego ziarna:

| Wersja | Różnica | 10 ziaren | Ziarno 42 | Wyraźnie poniżej zera w |
|---|---|---|---|---|
| „levels” | **zwykły minus zatrzymany** | -2,20 [-4,56; -0,94] | -0,84 [-1,76; -0,32] | 9 z 10 |
| „levels” | zatrzymany minus stałe zoptymalizowane wagi | -1,26 [-3,43; 1,42] | -2,13 [-3,36; -0,74] | 4 z 10 |
| „levels” | zatrzymany minus równe wagi | -16,49 [-26,23; -10,63] | -17,20 [-27,61; -11,01] | 10 z 10 |
| „relative” | zwykły minus zatrzymany | 0,01 [-0,06; 0,10] | 0,01 [-0,08; 0,12] | 0 z 10 |

Na „levels” zatrzymany krok ma średni błąd 0,1325, a zwykły 0,1303. Dla ziarna 42 to 0,1314 i 0,1306.

- **Liczby dla ziarna 42 są takie same jak we wcześniejszym jednorazowym rachunku** spoza repozytorium: 0,1314 i -0,84 [-1,76; -0,32].
- **Wniosek z 10 ziaren jest jednak inny.** Wcześniej pisaliśmy, że większość przewagi nad stałymi zoptymalizowanymi wagami to lepsza
  mieszanka na starcie. Dla ziarna 42 to prawda: dalsze zmiany dają 0,8 z 3,0 tysięcznych. Średnio jest odwrotnie: dalsze zmiany
  dają **2,2 z 3,5 tysięcznych**, czyli około 64%, a przewagi samego startu nie widać wyraźnie.
- Prawie cała przewaga nad **równymi wagami** (16,5 z 18,7 tysięcznych) powstaje już w rozgrzewce.
- Ustawienie kroku wybrano dla wag, które mogą się zmieniać, więc to porównanie lekko sprzyja zwykłemu krokowi.

#### Metody z korektą a prognoza bez modelu

Udział UP w ostatnich 12 paczkach ma Brier Score 0,2415. Błąd metody z korektą minus błąd tej prognozy, x 1000, wspólny przedział
z 10 ziaren, wariant B:

| Metoda z korektą | „relative” | Wyraźnie lepsza w | „levels” | Wyraźnie lepsza w |
|---|---|---|---|---|
| LR | -133,37 [-148,85; -117,07] | 10 z 10 | -107,99 [-124,99; -89,21] | 10 z 10 |
| RF | -143,72 [-159,53; -127,39] | 10 z 10 | -44,62 [-65,86; -18,55] | 10 z 10 |
| XGB | -142,62 [-158,37; -126,38] | 10 z 10 | -56,57 [-77,60; -28,83] | 10 z 10 |
| MLP | -137,66 [-153,54; -121,24] | 10 z 10 | -104,52 [-123,07; -84,94] | 10 z 10 |
| równe wagi | -141,37 [-157,12; -125,06] | 10 z 10 | -92,55 [-112,29; -70,22] | 10 z 10 |
| najlepszy stały krok | -143,69 [-159,50; -127,38] | 10 z 10 | -111,25 [-128,58; -92,49] | 10 z 10 |

Na Elec2 to łatwy sprawdzian, bo udział UP z całych dni nie mówi nic o porze dnia. Trudniejszym punktem odniesienia pozostaje
P(UP) przy znanej poprzedniej etykiecie.

**Co z tego wynika:**

- **Główna odpowiedź się trzyma.** Na „relative” nie wykazano, że zmienianie wag było potrzebne, na „levels” było.
- **Wielkość przewagi na „levels” jest niepewna.** Stały krok jest lepszy od stałych zoptymalizowanych wag o 1,4-4,2 tysięcznych
  w wariancie A i o 0,8-6,2 w wariancie B.
- **Przewaga stackingu na „relative” nie jest odporna.** W wariancie A jest lepszy w 10 z 10 ziaren, ale w wariancie B tylko
  w 4 z 10, a średnia różnica jest bliska zera. Na „levels” jest lepszy w 10 z 10 ziaren w obu wariantach.
- **Wybór ustawień MLP zależy od ziarna.** Walidacja wybiera te same ustawienia co dziś tylko w 2 z 10 ziaren na „relative” i w 3
  z 10 na „levels” (licząc ziarno 42). Ustawienia pozostałych modeli nie zmieniają się nigdy. Dlatego MLP ma największy rozrzut.
- **Na „levels” rozrzut jest większy od $\delta$.** Odchylenie błędu stałego kroku to 1,9 $\delta$ w wariancie A i 3,4 $\delta$
  w wariancie B. Także różnice między metodami, liczone na tym samym ziarnie, wahają się zwykle o 1 $\delta$ lub więcej. Różnica
  wielkości $\delta$ z jednego ziarna niczego tu więc nie dowodzi.
- **Na „relative” odchylenie różnic jest zwykle mniejsze od $\delta$.** Wyjątki to MLP w obu wariantach oraz stacking i równe
  wagi w wariancie B.

Ziarna opisują tylko losowość modeli. Dane są za każdym razem te same, więc 10 z 10 ziaren nie znaczy, że wynik powtórzy się na
innych danych. Ustawienia metod fuzji dobrano przy ziarnie 42, na tych samych paczkach.

### Co to znaczy dla bramki

- **Warunek stabilności jest teraz dużo trudniejszy.** Najspokojniejszy stały krok ma ruch wag 0,31 („relative”) i 0,29
  („levels”), więc bramka musiałaby zejść do 0,25 i 0,23. W pierwszym sprawdzeniu próg dla „levels” wynosił 1,40.
- W próbie poza tym repozytorium bramka **nie spełniła warunku stabilności na żadnej z dwóch wersji** Elec2.
- Pojedynczy model i stałe wagi zawsze mają nieruchome wagi, więc sama stabilność niczego nie dowodzi.
- Momentu zmiany na danych rzeczywistych nie znamy, więc warunku adaptacji nie da się tu sprawdzić. Dlatego
  [hipotezę](METHOD.md#warunki-hipotezy-i-margines-delta) rozstrzygają dane syntetyczne, a Elec2 pokazuje osobno warunki błędu
  i stabilności.

### Co daje korekta

| Cechy | Metoda | Korekta | Brier Score | Log Loss | Trafność | Ruch wag |
|---|---|---|---|---|---|---|
| „relative” | równe wagi | nie | 0,0993 | 0,3290 | 86,5% | 0,00 |
| „relative” | równe wagi | tak | 0,0989 | 0,3232 | 86,7% | 0,00 |
| „relative” | stały krok 1%, okno 32 | nie | 0,0978 | 0,3228 | 86,5% | 0,28 |
| „relative” | stały krok 1%, okno 32 | tak | 0,0975 | 0,3183 | 86,8% | 0,31 |
| „levels” | równe wagi | nie | 0,1842 | 0,5424 | 74,0% | 0,00 |
| „levels” | równe wagi | tak | 0,1486 | 0,4569 | 77,5% | 0,00 |
| „levels” | stały krok 1%, okno 8 | nie | 0,1548 | 0,4629 | 75,6% | 0,57 |
| „levels” | stały krok 1%, okno 8 | tak | 0,1306 | 0,4119 | 80,8% | 0,43 |

- Na „levels” **korekta bardzo pomaga**: błąd równych wag spada o 19%, a stałego kroku o 16%. Naprawia ona zaniżone prognozy.
- Na „relative” prawie nie ma czego naprawiać: błąd spada o mniej niż 1%.

Parametry stałego kroku w części ocenianej: „relative” $a$ od 0,80 do 1,49 i $d$ od -0,49 do 0,38; „levels” $a$ od 0,80 do 3,32
i $d$ od -0,17 do 4,30. Na „levels” prawie zawsze $d > 0$, a największe wartości wypadają około paczki 480.

### Autokorelacja prognoz

Korelacja prognoz modelu z jego prognozami sprzed 1 i 48 wierszy, w całym okresie strojenia:

| Model | „relative”, 1 | „relative”, 48 | „levels”, 1 | „levels”, 48 |
|---|---|---|---|---|
| LR | 0,83 | 0,52 | 0,88 | 0,58 |
| RF | 0,88 | 0,51 | 0,85 | 0,48 |
| XGB | 0,88 | 0,50 | 0,83 | 0,43 |
| MLP | 0,86 | 0,49 | 0,89 | 0,53 |

Sąsiednie prognozy są bardzo podobne, więc paczka 48 wierszy niesie dużo mniej informacji niż 48 niezależnych obserwacji.
Będzie to ważne przy sygnałach D i U.

## Jak to powtórzyć

```powershell
.venv\Scripts\python -m adaptive_fusion.elec2_data
.venv\Scripts\python -m adaptive_fusion.elec2_check
.venv\Scripts\python -m adaptive_fusion.elec2_seed_check
```

Drugie polecenie potrzebuje tabel z `comparison_check`. Liczy obie wersje cech i zapisuje tabele
oraz wykresy w `results/elec2/relative/` i `results/elec2/levels/`. Trzecie powtarza sprawdzenie dla 10 ziaren modeli bazowych.
Zapisuje tabele osobno, w `results/elec2_seeds/`, i trwa około 30 minut.

| Element | Miejsce | Testy |
|---|---|---|
| pobieranie, kontrola, kalendarz, wczytywanie | `elec2_data.py` | `tests/test_elec2_data.py` |
| cechy i punkty odniesienia | `elec2_features.py` | `tests/test_elec2_features.py`: wyciek przy opóźnieniu 0 i 2, osobno dla cen, zapotrzebowania i etykiet; ręczne przykłady; ceny pomnożone przez 2 |
| wybór ustawień | `setting_choice.py` | `tests/test_setting_choice.py` |
| sprawdzenie i wykresy | `elec2_check.py`, `elec2_figures.py`, część wspólna z NBA: `real_check.py`, `real_figures.py` | `tests/test_elec2_check.py`: zmiana okresu testowego niczego nie zmienia; $\delta$; zasada, kiedy zmienianie wag było potrzebne |
| odporność na ziarno modeli | `elec2_seed_check.py` | `tests/test_elec2_seed_check.py`: pierwsze ziarno daje główne wyniki; zmieniają się tylko prognozy RF i MLP; oba warianty; ręczny przykład rozrzutu i liczby ziaren |
| stałość wyników | - | `tests/test_elec2_check.py`: całe sprawdzenie na małej, zmyślonej tabeli daje liczby zapisane w teście; to samo dla danych syntetycznych robi `tests/test_saved_results.py` |

## Źródła

- OpenML, zbiór 151 `electricity`, wersja 1. <https://www.openml.org/d/151>
- Žliobaitė, I. (2013). How good is the Electricity benchmark for evaluating concept drift adaptation. arXiv:1301.3524.
  <https://arxiv.org/abs/1301.3524>
