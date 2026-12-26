# Zbiór Bank Marketing

**Status: dane, cechy, podział i modele bazowe gotowe i przetestowane. Metody fuzji sprawdzone tylko na okresie strojenia.**
Okres testowy (październik 2009 - listopad 2010) przeszedł kontrolę danych, ale jest nieużyty. To zbiór opcjonalny. Cech i podziału
nie potwierdziła jeszcze promotorka.

## Co to za dane

Jeden wiersz to jedna rozmowa telefoniczna portugalskiego banku z klientem. **Etykieta 1** oznacza, że klient założył lokatę
terminową („yes”), a 0, że nie („no”).

| Informacja | Wartość |
|---|---|
| Źródło | [UCI Machine Learning Repository, Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (strona otwarta 26.12.2026) |
| Autorzy | S. Moro, P. Rita, P. Cortez |
| DOI | [10.24432/C5K306](https://doi.org/10.24432/C5K306) |
| Licencja | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): wolno używać z podaniem autorów |
| Plik | `bank-additional-full.csv`: 41 188 wierszy, 21 kolumn, maj 2008 - listopad 2010, ułożone według daty |
| Miejsce | `data/bank/`, poza Git |
| SHA-256 | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |

Strona UCI opisuje głównie starszy plik, `bank-full.csv`. Nie opisuje pięciu wskaźników gospodarczych ani wartości 999 w kolumnie
`pdays`. Ich znaczenie odczytujemy więc z nazw i z samych danych.

## Kontrola danych

Polecenie `python -m adaptive_fusion.bank_data` sprawdza, czy:

- są wszystkie kolumny, we właściwej kolejności, a liczba wierszy się zgadza,
- nie ma pustych komórek, a w kolumnach liczbowych są liczby,
- etykieta to „yes” albo „no”, a nazwy miesięcy i dni tygodnia są znane,
- jest 26 oczekiwanych miesięcy we właściwej kolejności,
- każdy okres ma oczekiwaną liczbę wierszy.

**Prawdziwy plik przeszedł całą kontrolę.** 12 wierszy powtarza wcześniejszy wiersz co do znaku. Zostają w danych, bo to mogą być
różni klienci, a numeru klienta w pliku nie ma.

Udział odpowiedzi „tak” podajemy tylko dla uczenia i strojenia:

| Miesiąc | Rozmowy | Udział „tak” | | Miesiąc | Rozmowy | Udział „tak” |
|---|---|---|---|---|---|---|
| maj 2008 | 7763 | 3,1% | | marzec 2009 | 282 | 44,7% |
| czerwiec 2008 | 4374 | 4,3% | | kwiecień 2009 | 2458 | 18,0% |
| lipiec 2008 | 6685 | 6,1% | | maj 2009 | 5794 | 9,0% |
| sierpień 2008 | 5175 | 5,2% | | czerwiec 2009 | 715 | 36,9% |
| październik 2008 | 67 | 62,7% | | lipiec 2009 | 178 | 37,1% |
| listopad 2008 | 3616 | 5,3% | | sierpień 2009 | 770 | 34,3% |
| grudzień 2008 | 10 | 10,0% | | wrzesień 2009 | 267 | 39,7% |

Im mniej rozmów w miesiącu, tym na ogół większy udział „tak”. Bank dzwonił wtedy prawdopodobnie do starannie wybranych klientów, ale
plik tego nie mówi.

## Odtworzenie dat

Plik nie ma roku ani dnia miesiąca, tylko miesiąc i dzień tygodnia. Daty odtwarzamy z kolejności wierszy, więc **pliku nigdy nie
sortujemy**:

- **Rok** zaczyna się od 2008 i rośnie o 1, gdy numer miesiąca maleje, na przykład z grudnia na marzec.
- **Nowy dzień** zaczyna się, gdy zmienia się miesiąc albo dzień tygodnia.

**Przykład.** Kolejne wiersze: „maj, piątek”, „maj, piątek”, „maj, poniedziałek”, „czerwiec, poniedziałek”. To trzy dni: piątek
w maju, poniedziałek w maju i poniedziałek w czerwcu.

**Ograniczenie.** To rekonstrukcja, a nie data z banku. Dwa dni odległe dokładnie o tydzień, bez rozmów pomiędzy, wyglądają jak
jeden dzień.

## Czego nie używamy i dlaczego

- **`duration`, czyli długość rozmowy.** Znamy ją dopiero po rozmowie, a wtedy znamy też odpowiedź. To byłby wyciek.
- **`month`.** Marca, kwietnia i września w okresie uczenia w ogóle nie ma, więc model nie mógłby się o nich niczego nauczyć. Miesiąc
  służy tylko do podziału na okresy i paczki.

Obie kolumny są usuwane przy wczytywaniu, więc nie może z nich powstać żadna cecha.

## Cechy: dwie wersje

| Cecha | Wersja „client” | Wersja „economy” |
|---|---|---|
| wiek (`age`), liczba rozmów w tej kampanii (`campaign`), liczba kontaktów przed nią (`previous`) | tak | tak |
| `pdays_known`: 1, jeśli `pdays` jest różne od 999 | tak | tak |
| `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `day_of_week`, `poutcome` | tak | tak |
| pięć wskaźników gospodarczych: `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` | nie | tak |
| Liczba kolumn | 47 | 52 |

- **Tekst zamieniamy na kolumny 0/1**, po jednej na kategorię. „unknown” to kategoria jak każda inna. Kategorie poznajemy tylko
  z okresu uczenia, a nieznana później kategoria daje same zera. W okresie strojenia takiej nie ma.
- Przy wyborze ustawień modeli kategorie pochodzą tylko z rozmów sprzed walidacji.
- **Skalowanie** (tylko LR i MLP) także uczy się wyłącznie na okresie uczenia.
- **`pdays_known` nie znaczy „był wcześniejszy kontakt”.** 699 rozmów z okresu uczenia ma `previous` większe od zera, ale `pdays`
  równe 999. Cecha mówi tylko, że liczba dni jest znana.

### Dlaczego „economy” nie jest wersją główną

- **Możliwy wyciek.** Wskaźniki opisują okres, w którym odbyła się rozmowa. W dniu rozmowy prawdopodobnie nie były jeszcze
  ogłoszone. Plik nie podaje dat ogłoszenia, więc nie da się tego sprawdzić.
- **Zupełnie inne wartości później.** W 2008 roku wskaźniki przyjmują niewiele wartości, a w okresie strojenia zupełnie inne.
  Na przykład `euribor3m` wynosi w uczeniu od 3,05 do 5,05, a w strojeniu od 0,74 do 1,81. Modele muszą więc zgadywać poza
  zakresem, który znają.

### Przykład: jedna prawdziwa rozmowa z okresu uczenia

Wiersz 24 108 (licząc od 0), listopad 2008, środa, paczka 77. Klient odpowiedział „nie”.

| Kolumny w pliku | Wartość | Cechy |
|---|---|---|
| `age`, `campaign`, `previous` | 37, 1, 1 | te same liczby |
| `job` | admin. | `job=admin.` = 1, a 11 pozostałych kolumn zawodu = 0 |
| `marital`, `education` | married, university.degree | `marital=married` = 1, `education=university.degree` = 1 |
| `default`, `housing`, `loan` | no, yes, no | `default=no` = 1, `housing=yes` = 1, `loan=no` = 1 |
| `contact`, `day_of_week` | telephone, wed | `contact=telephone` = 1, `day_of_week=wed` = 1 |
| `poutcome` | success | `poutcome=success` = 1 |
| `pdays` | 6 | `pdays_known` = 1 |
| `month`, `duration` | nov, 119 | brak: nie są cechami |
| pięć wskaźników | -0,1; 93,2; -42; 4,286; 5195,8 | „client”: brak; „economy”: te same liczby |

LR i MLP dostają liczby po skalowaniu. Średni wiek w okresie uczenia to 40,20, a odchylenie 9,19, więc wiek 37 zamienia się w
$(37 - 40{,}20)/9{,}19 = -0{,}35$. W „economy” `euribor3m` zamienia się w $(4{,}286 - 4{,}817)/0{,}279 = -1{,}90$.

## Podział

**Paczka** to kolejne całe dni, dodawane, aż będzie co najmniej 50 rozmów. Nie przekracza granicy okresu, a ostatnia, za mała, jest
dołączana do poprzedniej. Numerujemy je od 0.

| Okres | Miesiące | Paczki | Liczba paczek | Rozmowy | Rozmowy w paczce |
|---|---|---|---|---|---|
| uczenie, część pierwsza | maj-sierpień 2008 | 0-74 | 75 | 23 997 | 61-569 |
| uczenie, walidacja | październik-grudzień 2008 | 75-81 | 7 | 3693 | 51-822 |
| strojenie, rozgrzewka | od marca 2009 | 82-101 | 20 | 2955 | 50-579 |
| strojenie, część oceniana | do września 2009 | 102-141 | 40 | 7509 | 50-616 |
| test | październik 2009 - listopad 2010 | od 142 | 51 | 3034 | 50-90 |

Rozgrzewka to pierwsza trzecia część paczek strojenia, zaokrąglona w dół. Przy opóźnieniu etykiet o $k$ paczek
(`label_delay`) ani modele, ani wybór ich ustawień nie korzystają z ostatnich $k$ paczek uczenia.

**Okres testowy nie jest całkiem nieznany.** To popularny, publiczny zbiór i ogólnie wiadomo, jak udział „tak” zmienia się w nim
w kolejnych latach. Niczego na okresie testowym jednak nie dobieraliśmy, nie liczymy na nim wyników i nie podajemy jego udziału „tak”.
Funkcja wczytująca domyślnie kończy na wrześniu 2009.

## Punkty odniesienia

- **zawsze „nie”**: tylko trafność,
- **udział „tak” w uczeniu**: stałe prawdopodobieństwo 0,0484,
- **dotychczasowy udział klasy 1**: uaktualniany po każdej paczce, ale liczony od początku uczenia, więc powolny,
- **udział „tak” w ostatnich 12 paczkach**: [prognoza bez modelu](METHOD.md#dodatki-do-opisu-wyników-na-danych-rzeczywistych), która szybko
  śledzi zmiany, tak jak korekta. Dodana po obejrzeniu wyników strojenia, a przed użyciem danych testowych.

**Trafność niewiele tu mówi.** Odpowiedzi „nie” jest dużo więcej, więc samo powtarzanie „nie” trafia w większości rozmów. Główną miarą
jest Brier Score.

## Wyniki na okresie strojenia

Wszystkie liczby dotyczą 40 paczek ocenianych, 102-141 (7509 rozmów). Główną miarą jest Brier Score. Błędy, różnice i $\delta$ liczymy
po rozmowach: każda liczy się raz. Ruch wag to zwykła suma po paczkach. Główne tabele pokazują ziarno 42 modeli bazowych, a obok jest
średnia z ziaren 42-51. Ustawienia modeli wybieramy od nowa dla każdego ziarna.

**Przedziały samego błędu są bardzo szerokie**, na przykład od 0,09 do 0,25. W maju 2009 paczki są duże, a „tak” jest rzadkie, więc
wynik losowania zależy od tego, ile majowych paczek się w nim znalazło. Porównania metod są dużo pewniejsze, bo obie metody oceniamy
na tych samych paczkach. Dlatego patrzymy na różnice.

### Modele bazowe

Ustawienia wybrano po Log Loss na październiku-grudniu 2008, po uczeniu na maju-sierpniu 2008. Potem modele nauczono na całym okresie
uczenia i zamrożono. Klas nie wyrównujemy wagami ani losowaniem.

| Model | „client” | „economy” | Na brzegu siatki |
|---|---|---|---|
| LR | `C` = 0,01 | `C` = 0,1 | „client”: `C` |
| RF | `min_samples_leaf` = 20, `max_features` = `sqrt` | tak samo | `min_samples_leaf` |
| XGB | `max_depth` = 2, 100 drzew | tak samo | `max_depth`, liczba drzew |
| MLP | 32 neurony, `alpha` = 1 | tak samo | liczba neuronów, `alpha` |

| Prognoza bez korekty | Brier, „client” | Średnia z 10 ziaren | Brier, „economy” | Średnia z 10 ziaren |
|---|---|---|---|---|
| LR | 0,1394 | 0,1394 | 0,1554 | 0,1554 |
| RF | 0,1411 | 0,1410 | 0,1376 | 0,1382 |
| XGB | 0,1411 | 0,1411 | 0,1426 | 0,1426 |
| MLP | 0,1369 | 0,1393 | 0,1530 | 0,1529 |
| udział „tak” w uczeniu | 0,1427 | - | 0,1427 | - |
| dotychczasowy udział klasy 1 | 0,1380 | - | 0,1380 | - |
| udział „tak” w ostatnich 12 paczkach | 0,1254 | - | 0,1254 | - |

Trafność wszystkich tych prognoz i zasady zawsze „nie” jest taka sama: 84,5%. Bez korekty żadna
prognoza modelu nie przekracza bowiem 0,5: największa to 0,31.

- **Modele bez korekty zapowiadają za mało „tak”.** Nauczyły się na okresie z udziałem 4,8%, a w paczkach ocenianych jest 15,5%.
- **Na „economy” widać zgadywanie poza znanym zakresem.** LR zapowiada tam średnio 0,00005, a MLP 0,008, czyli prawie na pewno „nie”.
  Dlatego są gorsze od stałej prognozy.
- **Wycieku nie widać.** Sygnałem do jego szukania byłby błąd o ponad 25% mniejszy od najlepszego punktu odniesienia, czyli poniżej
  0,1035. Żaden model nie jest nawet blisko.

### Metody fuzji

\* Ustawienia z Bank Marketing wybrano i oceniono na tych samych paczkach, więc te błędy są lekko zaniżone. Ustawień z danych
syntetycznych nie dobierano na tym zbiorze.

† Te metody uczą się raz, na rozgrzewce (paczki 82-101).

„Oba” oznacza, że ustawienie najdokładniejsze jest też najspokojniejsze. Różnica to Brier Score minus Brier Score najdokładniejszego
stałego kroku, razy 1000 (minus: mniejszy błąd), z **przybliżonym** przedziałem 95% z losowania bloków po 5 paczek. Kolumny „po
paczkach” pokazują zwykłą średnią, w której każda paczka liczy się tak samo. Dwie ostatnie kolumny to średnie z 10 ziaren.

**Wersja „client”** ($\delta$ = 0,0003694)

| Metoda | Ustawienie wybrane na | Ustawienie | Brier Score | Log Loss | Ruch wag | Różnica x 1000 | Brier Score po paczkach | Różnica po paczkach x 1000 | Średni Brier Score | Średni ruch wag |
|---|---|---|---|---|---|---|---|---|---|---|
| stały krok | Bank*, najdokładniejsze | krok 20%, okno 8 | 0,1216 | 0,4028 | 2,27 | punkt odniesienia | 0,1916 | - | 0,1228 | 1,74 |
| stały krok | Bank*, najspokojniejsze | krok 5%, okno 8 | 0,1218 | 0,4036 | 1,40 | 0,22 [0,06; 0,36] | 0,1918 | 0,20 [0,01; 0,42] | 0,1229 | 1,09 |
| stały krok | syntetyczne, najdokładniejsze | krok 10%, okno 2 | 0,1218 | 0,4035 | 3,65 | 0,17 [0,04; 0,37] | 0,1918 | 0,21 [0,04; 0,47] | 0,1229 | 3,43 |
| stały krok | syntetyczne, najspokojniejsze | krok 10%, okno 8 | 0,1217 | 0,4030 | 1,67 | 0,06 [-0,02; 0,07] | 0,1917 | 0,01 [-0,06; 0,05] | 0,1228 | 1,38 |
| stacking† | Bank*, najdokładniejsze | wejście prawdopodobieństwa, C 1 | 0,1225 | 0,4053 | - | 0,87 [0,29; 2,64] | 0,1937 | 2,10 [0,70; 3,17] | 0,1234 | - |
| stacking† | syntetyczne, najdokładniejsze | wejście logity, C 0,01 | 0,1230 | 0,4063 | - | 1,39 [0,69; 3,34] | 0,1944 | 2,79 [1,16; 4,15] | 0,1236 | - |
| ważenie według straty | Bank*, najdokładniejsze | okno 16, potęga 320 | 0,1216 | 0,4027 | 0,22 | -0,04 [-0,10; 0,04] | 0,1915 | -0,09 [-0,28; 0,05] | 0,1229 | 0,77 |
| ważenie według straty | syntetyczne, najdokładniejsze | okno 8, potęga 80 | 0,1219 | 0,4038 | 1,19 | 0,33 [0,14; 1,00] | 0,1922 | 0,59 [0,24; 1,09] | 0,1233 | 0,92 |
| DMA | Bank*, oba | zapominanie 0,5, przełączanie tak | 0,1216 | 0,4027 | 0,01 | -0,05 [-0,13; 0,01] | 0,1915 | -0,12 [-0,31; 0,01] | 0,1229 | 5,00 |
| DMA | syntetyczne, najdokładniejsze | zapominanie 0,9, przełączanie nie | 0,1216 | 0,4027 | 0,04 | -0,05 [-0,12; 0,01] | 0,1915 | -0,12 [-0,31; 0,01] | 0,1228 | 1,73 |
| DMA | syntetyczne, najspokojniejsze | zapominanie 1, przełączanie nie | 0,1216 | 0,4027 | 0,01 | -0,05 [-0,13; 0,01] | 0,1915 | -0,12 [-0,31; 0,01] | 0,1229 | 0,47 |
| QP-Bayes | Bank*, najdokładniejsze | r 0,003, s0 0,1 | 0,1217 | 0,4032 | 3,34 | 0,06 [0,00; 0,16] | 0,1917 | 0,02 [-0,07; 0,12] | 0,1228 | 2,55 |
| QP-Bayes | Bank*, najspokojniejsze | r 0,0003, s0 0,01 | 0,1220 | 0,4041 | 1,34 | 0,41 [0,21; 1,01] | 0,1924 | 0,74 [0,28; 1,19] | 0,1231 | 0,95 |
| QP-Bayes | syntetyczne, najdokładniejsze | r 0,01, s0 0,1 | 0,1217 | 0,4033 | 5,02 | 0,07 [-0,02; 0,19] | 0,1916 | 0,00 [-0,12; 0,15] | 0,1228 | 3,63 |
| QP-Bayes | syntetyczne, najspokojniejsze | r 0,003, s0 0,1 | 0,1217 | 0,4032 | 3,34 | 0,06 [0,00; 0,16] | 0,1917 | 0,02 [-0,07; 0,12] | 0,1228 | 2,55 |
| QP-Bayes, wagi nie widzą korekty | Bank*, najdokładniejsze | r 0,01, s0 0,01 | 0,1216 | 0,4027 | 0,12 | -0,05 [-0,13; 0,01] | 0,1915 | -0,12 [-0,31; 0,00] | 0,1228 | 1,12 |
| QP-Bayes, wagi nie widzą korekty | Bank*, najspokojniejsze | r 0, s0 0,1 | 0,1216 | 0,4027 | 0,00 | -0,05 [-0,13; 0,01] | 0,1915 | -0,12 [-0,31; 0,00] | 0,1229 | 0,46 |
| QP-Bayes, wagi nie widzą korekty | syntetyczne, oba | r 0,01, s0 0,1 | 0,1216 | 0,4027 | 0,00 | -0,05 [-0,13; 0,01] | 0,1915 | -0,12 [-0,31; 0,00] | 0,1228 | 1,08 |
| BOA | Bank*, najdokładniejsze | zapominanie 0,15, stały udział 0 | 0,1221 | 0,4046 | 5,18 | 0,45 [0,19; 0,82] | 0,1921 | 0,49 [0,11; 1,09] | 0,1229 | 3,38 |
| BOA | Bank*, najspokojniejsze | zapominanie 0,03, stały udział 0 | 0,1223 | 0,4051 | 1,73 | 0,72 [0,26; 2,25] | 0,1928 | 1,12 [0,16; 2,68] | 0,1229 | 1,23 |
| BOA | syntetyczne, najdokładniejsze | zapominanie 0,05, stały udział 0,02 | 0,1222 | 0,4047 | 2,97 | 0,57 [0,24; 1,51] | 0,1924 | 0,76 [0,14; 1,73] | 0,1229 | 1,39 |
| BOA | syntetyczne, najspokojniejsze | zapominanie 0,05, stały udział 0 | 0,1222 | 0,4048 | 1,83 | 0,60 [0,22; 1,78] | 0,1925 | 0,83 [0,10; 2,02] | 0,1229 | 1,28 |
| równe wagi | bez strojenia | - | 0,1231 | 0,4069 | 0,00 | 1,53 [0,60; 4,49] | 0,1952 | 3,54 [1,30; 5,41] | 0,1238 | 0,00 |
| stałe zoptymalizowane wagi† | bez strojenia | - | 0,1216 | 0,4027 | 0,00 | -0,05 [-0,13; 0,01] | 0,1915 | -0,12 [-0,31; 0,00] | 0,1229 | 0,00 |
| LR | bez strojenia | - | 0,1231 | 0,4068 | 0,00 | 1,53 [0,62; 4,44] | 0,1952 | 3,52 [1,20; 5,50] | 0,1231 | 0,00 |
| RF | bez strojenia | - | 0,1253 | 0,4145 | 0,00 | 3,64 [1,62; 10,92] | 0,1998 | 8,13 [3,84; 12,11] | 0,1253 | 0,00 |
| XGB | bez strojenia | - | 0,1246 | 0,4115 | 0,00 | 2,95 [1,22; 9,08] | 0,1986 | 6,94 [2,96; 10,56] | 0,1246 | 0,00 |
| MLP (wybrany z góry, najlepszy po fakcie) | bez strojenia | - | 0,1216 | 0,4027 | 0,00 | -0,05 [-0,13; 0,01] | 0,1915 | -0,12 [-0,31; 0,00] | 0,1230 | 0,00 |

**Wersja „economy”** ($\delta$ = 0,0003683)

| Metoda | Ustawienie wybrane na | Ustawienie | Brier Score | Log Loss | Ruch wag | Różnica x 1000 | Brier Score po paczkach | Różnica po paczkach x 1000 | Średni Brier Score | Średni ruch wag |
|---|---|---|---|---|---|---|---|---|---|---|
| stały krok | Bank*, najdokładniejsze | krok 50%, okno 32 | 0,1213 | 0,3997 | 2,69 | punkt odniesienia | 0,1918 | - | 0,1222 | 2,93 |
| stały krok | Bank*, najspokojniejsze | krok 20%, okno 32 | 0,1216 | 0,4007 | 2,17 | 0,27 [0,04; 0,87] | 0,1921 | 0,30 [-0,08; 1,06] | 0,1225 | 1,82 |
| stały krok | syntetyczne, najdokładniejsze | krok 10%, okno 2 | 0,1220 | 0,4014 | 4,04 | 0,66 [-0,25; 4,23] | 0,1939 | 2,15 [0,66; 4,18] | 0,1227 | 3,75 |
| stały krok | syntetyczne, najspokojniejsze | krok 10%, okno 8 | 0,1224 | 0,4030 | 1,33 | 1,09 [0,16; 4,94] | 0,1943 | 2,52 [0,93; 4,97] | 0,1236 | 1,69 |
| stacking† | Bank*, najdokładniejsze | wejście prawdopodobieństwa, C 1000000 | 0,1195 | 0,3925 | - | -1,79 [-6,13; 0,32] | 0,1893 | -2,54 [-7,52; 1,01] | 0,1203 | - |
| stacking† | syntetyczne, najdokładniejsze | wejście logity, C 0,01 | 0,1218 | 0,4006 | - | 0,50 [-0,25; 3,63] | 0,1931 | 1,27 [-0,08; 3,73] | 0,1224 | - |
| ważenie według straty | Bank*, najdokładniejsze | okno 4, potęga 80 | 0,1221 | 0,4022 | 1,42 | 0,84 [0,28; 2,35] | 0,1934 | 1,57 [0,50; 3,00] | 0,1228 | 1,58 |
| ważenie według straty | syntetyczne, najdokładniejsze | okno 8, potęga 80 | 0,1222 | 0,4024 | 1,13 | 0,93 [0,35; 2,48] | 0,1935 | 1,67 [0,65; 3,05] | 0,1229 | 1,21 |
| DMA | Bank*, najdokładniejsze | zapominanie 0,5, przełączanie nie | 0,1221 | 0,4022 | 2,23 | 0,84 [0,31; 2,33] | 0,1933 | 1,56 [0,49; 2,99] | 0,1228 | 2,32 |
| DMA | Bank*, najspokojniejsze | zapominanie 1, przełączanie nie | 0,1223 | 0,4024 | 0,01 | 0,97 [0,37; 2,28] | 0,1934 | 1,56 [0,47; 2,98] | 0,1229 | 0,04 |
| DMA | syntetyczne, najdokładniejsze | zapominanie 0,9, przełączanie nie | 0,1223 | 0,4024 | 0,05 | 0,97 [0,37; 2,28] | 0,1934 | 1,56 [0,47; 2,98] | 0,1229 | 0,18 |
| DMA | syntetyczne, najspokojniejsze | zapominanie 1, przełączanie nie | 0,1223 | 0,4024 | 0,01 | 0,97 [0,37; 2,28] | 0,1934 | 1,56 [0,47; 2,98] | 0,1229 | 0,04 |
| QP-Bayes | Bank*, najdokładniejsze | r 0,03, s0 0,01 | 0,1211 | 0,3984 | 9,58 | -0,17 [-0,93; 2,04] | 0,1929 | 1,06 [0,06; 2,42] | 0,1222 | 9,64 |
| QP-Bayes | Bank*, najspokojniejsze | r 0,01, s0 0,01 | 0,1214 | 0,3989 | 6,74 | 0,06 [-0,74; 2,60] | 0,1930 | 1,22 [-0,02; 2,86] | 0,1222 | 6,74 |
| QP-Bayes | syntetyczne, najdokładniejsze | r 0,01, s0 0,1 | 0,1214 | 0,3989 | 6,75 | 0,06 [-0,74; 2,60] | 0,1930 | 1,22 [-0,02; 2,87] | 0,1222 | 6,75 |
| QP-Bayes | syntetyczne, najspokojniejsze | r 0,003, s0 0,1 | 0,1217 | 0,4000 | 3,95 | 0,42 [-0,50; 3,41] | 0,1935 | 1,72 [0,34; 3,41] | 0,1225 | 3,95 |
| QP-Bayes, wagi nie widzą korekty | Bank*, najdokładniejsze | r 0,001, s0 0,01 | 0,1222 | 0,4024 | 0,55 | 0,91 [0,35; 2,38] | 0,1934 | 1,60 [0,56; 3,00] | 0,1228 | 0,52 |
| QP-Bayes, wagi nie widzą korekty | Bank*, najspokojniejsze | r 0, s0 0,1 | 0,1223 | 0,4024 | 0,00 | 0,97 [0,37; 2,28] | 0,1934 | 1,56 [0,47; 2,98] | 0,1229 | 0,00 |
| QP-Bayes, wagi nie widzą korekty | syntetyczne, oba | r 0,01, s0 0,1 | 0,1223 | 0,4024 | 0,00 | 0,97 [0,37; 2,28] | 0,1934 | 1,56 [0,47; 2,98] | 0,1229 | 0,05 |
| BOA | Bank*, najdokładniejsze | zapominanie 0,5, stały udział 0,02 | 0,1220 | 0,4027 | 8,92 | 0,72 [0,20; 2,94] | 0,1936 | 1,83 [0,92; 3,25] | 0,1228 | 9,01 |
| BOA | Bank*, najspokojniejsze | zapominanie 0,3, stały udział 0,02 | 0,1222 | 0,4033 | 6,23 | 0,90 [0,26; 3,89] | 0,1940 | 2,20 [1,20; 3,86] | 0,1229 | 6,23 |
| BOA | syntetyczne, najdokładniejsze | zapominanie 0,05, stały udział 0,02 | 0,1243 | 0,4119 | 1,97 | 3,01 [0,51; 13,46] | 0,1977 | 5,90 [1,57; 14,12] | 0,1244 | 1,89 |
| BOA | syntetyczne, najspokojniejsze | zapominanie 0,05, stały udział 0 | 0,1252 | 0,4152 | 1,69 | 3,90 [0,60; 16,58] | 0,1993 | 7,51 [1,69; 18,26] | 0,1253 | 1,74 |
| równe wagi | bez strojenia | - | 0,1228 | 0,4045 | 0,00 | 1,47 [0,29; 6,22] | 0,1950 | 3,23 [1,12; 6,74] | 0,1233 | 0,00 |
| stałe zoptymalizowane wagi† | bez strojenia | - | 0,1223 | 0,4024 | 0,00 | 0,97 [0,37; 2,28] | 0,1934 | 1,56 [0,47; 2,98] | 0,1229 | 0,00 |
| LR | bez strojenia | - | 0,1254 | 0,4158 | 0,00 | 4,09 [0,61; 17,48] | 0,2000 | 8,21 [1,84; 19,96] | 0,1254 | 0,00 |
| RF (najlepszy po fakcie) | bez strojenia | - | 0,1223 | 0,4024 | 0,00 | 0,97 [0,37; 2,28] | 0,1934 | 1,56 [0,47; 2,98] | 0,1229 | 0,00 |
| XGB (wybrany z góry) | bez strojenia | - | 0,1250 | 0,4137 | 0,00 | 3,67 [0,42; 16,35] | 0,1994 | 7,61 [1,54; 18,85] | 0,1250 | 0,00 |
| MLP | bez strojenia | - | 0,1226 | 0,4044 | 0,00 | 1,26 [-1,21; 11,05] | 0,1956 | 3,77 [-1,07; 12,71] | 0,1230 | 0,00 |

W obu wersjach o $\delta$ zdecydowało 0,3% błędu równych wag.

**Brzegi siatek.** Najwięcej brzegów jest w „economy”: stały krok (krok 50%, okno 32), stacking (C 1000000), ważenie według straty
(okno 4), DMA (zapominanie 0,5) i BOA (zapominanie 0,5). Na „client”: ważenie według straty (potęga 320) i DMA (zapominanie 0,5). Siatek
nie poszerzamy. Wszystkie dopasowania stackingu się zbiegły.

### Zwykła średnia po paczkach i największe paczki

Trzy największe oceniane paczki (108-110, wszystkie z maja 2009) mają **24,0% ocenianych rozmów**. Mogłyby więc zdecydować o wyniku.

| | „client” | „economy” |
|---|---|---|
| stały krok wygrywa z równymi wagami, ziarno 42 | 31 z 40 paczek | 25 z 40 |
| to samo po uśrednieniu błędów z 10 ziaren | 31 z 40 | 30 z 40 |
| stały krok wygrywa ze stałymi zoptymalizowanymi wagami, ziarno 42 | 9 z 40 | 25 z 40 |
| to samo po uśrednieniu błędów z 10 ziaren | 30 z 40 | 27 z 40 |
| werdykt przy zwykłej średniej po paczkach | bez zmian | bez zmian |

**Główne wnioski się nie zmieniają.** Na „client” obie średnie są zgodne we wszystkich wierszach tabeli. Na „economy” różnią się
w czterech:

| Ustawienie | Różnica ważona rozmowami | Różnica po paczkach | Co się zmienia |
|---|---|---|---|
| QP-Bayes, r 0,03, s0 0,01 | -0,17 [-0,93; 2,04] | 1,06 [0,06; 2,42] | znak: przy zwykłej średniej QP-Bayes jest gorszy od stałego kroku |
| stały krok 20%, okno 32 | 0,27 [0,04; 0,87] | 0,30 [-0,08; 1,06] | przestaje być wyraźnie gorszy |
| stały krok 10%, okno 2 | 0,66 [-0,25; 4,23] | 2,15 [0,66; 4,18] | staje się wyraźnie gorszy |
| QP-Bayes, r 0,003, s0 0,1 | 0,42 [-0,50; 3,41] | 1,72 [0,34; 3,41] | staje się wyraźnie gorszy |

Główną miarą pozostaje średnia ważona.

### Korekta a wagi

Brier Score ze [wspólnym przedziałem z 10 ziaren](METHOD.md#kiedy-zmienianie-wag-było-potrzebne). Bez korekty wagi także dobieramy na
prognozach bez korekty, a najlepszy stały krok wybieramy z tych samych 24 ustawień.

| Wersja | Metoda | Bez korekty | Z korektą | Ziarno 42: bez korekty | Ziarno 42: z korektą |
|---|---|---|---|---|---|
| „client” | równe wagi | 0,1402 [0,0944; 0,3126] | 0,1238 [0,0898; 0,2451] | 0,1395 | 0,1231 |
| „client” | stałe zoptymalizowane wagi | 0,1391 [0,0938; 0,3092] | 0,1229 [0,0894; 0,2426] | 0,1369 | 0,1216 |
| „client” | najlepszy stały krok | 0,1390 [0,0938; 0,3089] | 0,1228 [0,0893; 0,2423] | 0,1369 | 0,1216 |
| „economy” | równe wagi | 0,1465 [0,0980; 0,3293] | 0,1233 [0,0900; 0,2426] | 0,1464 | 0,1228 |
| „economy” | stałe zoptymalizowane wagi | 0,1382 [0,0939; 0,3045] | 0,1229 [0,0903; 0,2396] | 0,1376 | 0,1223 |
| „economy” | najlepszy stały krok | 0,1382 [0,0939; 0,3045] | 0,1221 [0,0895; 0,2387] | 0,1376 | 0,1213 |

**Ile z zysku daje korekta, ile dobór wag, a ile ich zmienianie.** Cały zysk to droga od równych wag bez korekty do najlepszego stałego
kroku z korektą. Dzielimy ją na trzy części:

- **korekta**: ta sama metoda z korektą zamiast bez niej,
- **dobór wag**: stałe zoptymalizowane wagi zamiast równych,
- **zmienianie wag**: najlepszy stały krok zamiast stałych zoptymalizowanych wag.

Wielkość części zależy od kolejności, dlatego podajemy obie. Zysk x 1000 (plus: mniejszy błąd), ze wspólnym przedziałem z 10 ziaren:

| Kolejność | Część zysku | „client” | Procent | „economy” | Procent |
|---|---|---|---|---|---|
| najpierw korekta, potem wagi | korekta | 16,40 [3,41; 69,99] | 94% | 23,25 [7,11; 87,89] | 95% |
| | dobór wag | 0,84 [0,33; 2,53] | 5% | 0,41 [-0,49; 3,91] | 2% |
| | zmienianie wag | 0,16 [-0,01; 0,63] | 1% | 0,73 [0,17; 1,25] | 3% |
| najpierw wagi, potem korekta | dobór wag | 1,04 [0,42; 3,34] | 6% | 8,32 [4,00; 25,09] | 34% |
| | zmienianie wag | 0,08 [0,00; 0,36] | 0% | 0,00 [0,00; 0,00] | 0% |
| | korekta | 16,28 [3,36; 69,38] | 94% | 16,07 [3,53; 67,00] | 66% |
| obie | razem | 17,40 [3,92; 72,69] | 100% | 24,39 [7,73; 91,34] | 100% |

- **Korekta daje 94-95% zysku, gdy dodajemy ją jako pierwszą.** Gdy najpierw dobieramy wagi, na „client” to nadal 94%, ale na „economy”
  już tylko **66%**. Korekta jest więc największą częścią w obu kolejnościach, a zdanie o 95% na „economy” dotyczy tylko pierwszej z nich.
- **Na „economy” korekta i dobór wag częściowo naprawiają to samo.** Bez korekty równe wagi psują LR i MLP, które prawie zawsze
  zapowiadają „nie”. Pomaga wtedy oddanie całej wagi RF (8,3 tysięcznych). Gdy korekta działa, ten dobór daje tylko 0,4, a jego
  przedział zawiera zero.
- **Samo zmienianie wag daje mało w każdej kolejności**: najwyżej 0,7 tysięcznych, czyli 3% zysku. Wyraźne jest tylko na „economy”
  z korektą. Wzorzec „bez korekty zysk wyraźny, z korektą nie” więc nie występuje.
- Dla ziarna 42 korekta dodana jako pierwsza daje 91% na „client” i 94% na „economy”, a dodana na końcu 85% i 65%.

To opis, a nie dowód przyczyny. Wykresy `correction_and_weights.png` pokazują to samo: prognoza bez korekty stoi w miejscu, a prognoza
z korektą podąża za udziałem „tak”, ale z opóźnieniem. Na przykład w czerwcu 2009 dogania go dopiero po kilku paczkach.

### Modele z korektą a prognoza bez modelu

Udział „tak” w ostatnich 12 paczkach ma Brier Score **0,1254**, bez żadnego modelu. To dużo mniej niż modele bez korekty
(0,137-0,155). Tabela pokazuje, ile modele dodają do samego śledzenia tego udziału: błąd metody **z korektą** minus błąd tej prognozy,
x 1000, ze wspólnym przedziałem. „Lepsza w” to liczba ziaren, w których cały przedział tego ziarna leży poniżej zera:

| Metoda z korektą | „client” | Lepsza w | „economy” | Lepsza w |
|---|---|---|---|---|
| LR | -2,26 [-7,21; -1,04] | 10 z 10 | 0,00 [0,00; 0,01] | 0 z 10 |
| RF | -0,15 [-0,91; 0,18] | 0 z 10 | -2,53 [-12,65; 0,19] | 1 z 10 |
| XGB | -0,84 [-2,63; -0,39] | 10 z 10 | -0,42 [-1,14; -0,09] | 10 z 10 |
| MLP | -2,44 [-7,60; -1,13] | 10 z 10 | -2,42 [-5,54; -1,12] | 10 z 10 |
| równe wagi | -1,64 [-5,28; -0,78] | 10 z 10 | -2,12 [-8,74; -0,18] | 10 z 10 |
| najlepszy stały krok | -2,64 [-8,18; -1,21] | 10 z 10 | -3,26 [-13,13; -0,61] | 10 z 10 |

- **Połączone modele z korektą są wyraźnie lepsze od samego śledzenia**, ale o 1,6-3,3 tysięcznych, czyli o 1-3% błędu.
- **Nie każdy model coś dodaje.** Dla RF nie widać tego w żadnej wersji. Na „economy” ma on dużą średnią przewagę, ale bardzo
  niepewną.
- **LR na „economy” nie dodaje niczego**: po korekcie jest praktycznie tą samą prognozą. Zapowiada zawsze prawie zero, więc korekta
  zamienia ją w udział „tak” z ostatnich 12 paczek.
- **Dużą część zysku korekty da się więc uzyskać bez modeli**, śledząc sam udział „tak”.

### Czy pomagają dalsze zmiany, czy lepszy start?

[Zatrzymany stały krok](METHOD.md#dodatki-do-opisu-wyników-na-danych-rzeczywistych) zmienia wagi tylko do końca rozgrzewki, a jego korekta
działa dalej. To tylko opis, nie część zasady. Różnice błędu x 1000, ze wspólnym przedziałem:

| Różnica | „client” | Wyraźnie poniżej zera w | „economy” | Wyraźnie poniżej zera w |
|---|---|---|---|---|
| **zwykły minus zatrzymany** | -0,17 [-0,56; -0,05] | 9 z 10 | -0,86 [-3,44; -0,23] | 8 z 10 |
| zatrzymany minus stałe zoptymalizowane wagi | 0,01 [-0,28; 0,27] | 3 z 10 | 0,13 [-0,60; 3,00] | 0 z 10 |
| zatrzymany minus równe wagi | -0,83 [-2,46; -0,34] | 10 z 10 | -0,28 [-1,01; -0,03] | 5 z 10 |

Zatrzymany stały krok ma średni błąd 0,1229 na „client” i 0,1230 na „economy”, a zwykły 0,1228 i 0,1221.

- **„economy”: przewaga nad stałymi wagami bierze się z dalszych zmian**, a nie z lepszego startu. Zatrzymany krok nie jest
  od nich wyraźnie lepszy, a średnio jest nawet minimalnie gorszy.
- **„client”: dalsze zmiany też pomagają, ale zysk jest mniejszy od $\delta$** (0,17 wobec 0,37 tysięcznych). Werdykt „nie wykazano”
  się nie zmienia, bo zasada porównuje stały krok ze stałymi i z równymi wagami, a nie z zatrzymanym.
- Ustawienie kroku wybrano dla wag, które mogą się zmieniać, więc to porównanie lekko sprzyja zwykłemu krokowi.

### Odpowiedzi

**1. Czy modele bazowe są lepsze od punktów odniesienia?**

- **Bez korekty: nie.** Na „client” od obu stałych prognoz lepszy jest tylko MLP i tylko dla ziarna 42, czyli w 1 z 10 ziaren. LR, RF
  i XGB są wyraźnie gorsze od dotychczasowego udziału klasy 1. Na „economy” żaden model nie jest wyraźnie lepszy od obu prognoz, poza
  RF w 1 z 10 ziaren, a LR i MLP są wyraźnie gorsze od obu.
- **Z korektą: częściowo.** Najważniejsze jest porównanie z [udziałem „tak” z ostatnich 12 paczek](#modele-z-korektą-a-prognoza-bez-modelu),
  bo śledzi on zmiany tak samo szybko jak korekta. Na „client” wyraźnie lepsze są od niego LR, XGB i MLP (10 z 10 ziaren), a RF
  nie (0 z 10). Na „economy” wyraźnie lepsze są XGB i MLP (10 z 10), a LR (0 z 10) i RF (1 z 10) nie.
- **Równe wagi i najlepszy stały krok z korektą są lepsze w obu wersjach**, w 10 z 10 ziaren, ale przewaga jest mała: 1,6-3,3
  tysięcznych.
- Od powolnego dotychczasowego udziału klasy 1 wszystkie cztery modele z korektą są wyraźnie lepsze w 10 z 10 ziaren, o 0,013-0,016.
  To łatwy sprawdzian: większość tej przewagi (0,0126) ma już sama prognoza z ostatnich 12 paczek.

**2. Czy zmienianie wag było potrzebne?** Różnice to błąd najlepszego stałego kroku minus błąd drugiej metody, x 1000:

| Wersja | Porównanie | 10 ziaren (decyduje) | Ziarno 42 | 10 ziaren, zwykła średnia po paczkach |
|---|---|---|---|---|
| „client” | ze stałymi zoptymalizowanymi wagami | -0,16 [-0,63; 0,01] | 0,05 [-0,01; 0,13] | -0,38 [-0,94; 0,03] |
| „client” | z równymi wagami | -1,00 [-2,99; -0,40] | -1,53 [-4,49; -0,60] | -2,29 [-3,50; -0,99] |
| „economy” | ze stałymi zoptymalizowanymi wagami | -0,73 [-1,25; -0,17] | -0,97 [-2,28; -0,37] | -0,78 [-1,67; -0,11] |
| „economy” | z równymi wagami | -1,14 [-4,41; -0,33] | -1,47 [-6,22; -0,29] | -2,16 [-4,98; -0,51] |

- **„client”: nie wykazano, że zmienianie wag było potrzebne.** Stały krok jest wyraźnie lepszy od równych wag, ale nie od stałych
  zoptymalizowanych. Według starszej zasady wychodzi to samo. Wynik jest blisko granicy: przy blokach po 3 paczki przedział dla stałych
  wag ledwo omija zero i odpowiedź brzmi „tak, ale zysk jest pomijalny”. Przy blokach po 5 i po 10 pozostaje bez zmian. Osobno liczone ziarna
  dają „tak” w 3 z 10.
- **„economy”: tak**, według nowej i starszej zasady, przy każdej długości bloków i przy zwykłej średniej po paczkach. Zysk jest
  większy od $\delta$ (0,37 tysięcznych), ale mały. Osobno liczone ziarna dają „tak” tylko w 5 z 10. Wspólny werdykt jest pewniejszy, bo
  średnia z 10 ziaren waha się mniej niż jedno ziarno.
- **Skąd jest zysk na „economy”?** Z dalszych zmian wag, a nie z lepszego startu, co pokazuje [zatrzymany stały
  krok](#czy-pomagają-dalsze-zmiany-czy-lepszy-start). Krok wybrano jednak spośród 24 ustawień na tych samych paczkach, co mu lekko sprzyja.
- **Stałe zoptymalizowane wagi oddają tu wszystko jednemu modelowi**: na „economy” zawsze RF, a na „client” MLP w 5 ziarnach i LR w 5.

**3. Ile daje korekta, a ile zmienianie wag?** Korekta dodana jako pierwsza daje 94% zysku na „client” i 95% na „economy”, a dodana po
wagach 94% i 66%. Zmienianie wag, oddzielone od ich doboru, daje w każdej kolejności najwyżej 3%. Szczegóły są [wyżej](#korekta-a-wagi).

**4. Czy ustawienia z danych syntetycznych są tu dobre?** O ile większy jest błąd niż przy najlepszym ustawieniu tej samej metody
z tego zbioru, dla ziarna 42 i średnio z 10 ziaren:

| Metoda | „client”, najdokładniejsze | „client”, najspokojniejsze | „economy”, najdokładniejsze | „economy”, najspokojniejsze |
|---|---|---|---|---|
| stały krok | 0,4 i 0,3 | 0,2 i 0,1 | 1,8 i 1,4 | 3,0 i 4,0 |
| stacking | 1,4 i 1,6 | - | 6,2 i 5,6 | - |
| ważenie według straty | 1,0 i 1,0 | - | 0,2 i 0,2 | - |
| DMA | 0,0 i 0,1 | 0,0 i 0,2 | 0,3 i 0,3 | 0,3 i 0,3 |
| QP-Bayes | 0,0 i 0,0 | 0,0 i 0,0 | 0,6 i 0,2 | 1,6 i 1,0 |
| QP-Bayes, wagi nie widzą korekty | 0,0 i 0,1 | 0,0 i 0,1 | 0,2 i 0,1 | 0,2 i 0,1 |
| BOA | 0,3 i 0,2 | 0,4 i 0,2 | 6,2 i 4,5 | 8,6 i 7,0 |

- **„client”: tak**, prawie wszystkie mieszczą się w 1 $\delta$. Wyjątkiem jest stacking, a ważenie według straty jest na granicy.
- **„economy”: częściowo.** Dobre są ustawienia ważenia według straty, DMA i QP-Bayes, a jego najspokojniejsze ustawienie jest na
  granicy. **Dla stałego kroku, stackingu i BOA nie są dobre.** Ten zbiór woli duże kroki, a dane syntetyczne wybrały małe.

### Ziarna modeli bazowych

- Walidacja wybiera te same ustawienia modeli co dla ziarna 42 w **7 z 10 ziaren na „client” i w 6 z 10 na „economy”**, licząc ziarno 42.
  Zmienia się liczba neuronów MLP (8 zamiast 32), a raz na „economy” `min_samples_leaf` lasu (5 zamiast 20).
- Odchylenie błędu stałego kroku między ziarnami to 1,5 $\delta$ na „client” i 2,0 $\delta$ na „economy”. Różnica wielkości $\delta$
  z jednego ziarna niczego więc nie dowodzi.
- **Ziarno 42 jest na „client” wyjątkowo dobre dla MLP**: 0,1369 bez korekty, a średnio 0,1393.
- Dane są za każdym razem te same, więc zgodność ziaren nie znaczy, że wynik powtórzy się na innych danych.

### Co to znaczy dla bramki

- Na „client” bramka powinna **nie szkodzić**, bo zmienianie wag nie daje wykazanego zysku nad stałymi wagami.
- Na „economy” zysk jest, ale mały, a ta wersja ma opisane wyżej wady. Nie warto opierać na niej głównego wniosku.
- Zbiór dobrze pokazuje, że **zmianę udziału klas obsługuje korekta**, a nie wagi.

### Ograniczenia

- **Ustawienia modeli wybieramy tylko na 7 paczkach**, od października do grudnia 2008. 80% tych rozmów (2959 z 3693) to klienci bez
  wcześniejszego kontaktu, a w 67 rozmowach z października „tak” powiedziało aż 62,7%. Wybór ustawień może więc być przypadkowy, co widać
  po ziarnach. Podziału z tego powodu nie zmieniamy.
- **Modele prawie nie znają klientów z wcześniejszym kontaktem.** Do sierpnia 2008 nie ma ani jednego (`poutcome` to zawsze
  „nonexistent”). W okresie strojenia ma go 3224 z 10 464 rozmów. Znaną liczbę dni (`pdays_known` = 1) ma w uczeniu tylko 35 rozmów,
  a w strojeniu 523. Po skalowaniu ta cecha ma dla LR i MLP wartość około 28 odchyleń.
- **Daty są odtworzone**, a nie podane przez bank.
- **Nie znamy zasad, według których bank wybierał klientów.** Zmiana udziału „tak” może wynikać z innego doboru klientów, a nie ze zmiany
  ich zachowania.
- W wersji „economy” wskaźniki mogą być [wyciekiem](#dlaczego-economy-nie-jest-wersją-główną).
- Ustawienia metod wybrano na tych samych paczkach, na których je oceniono. To jeden zbiór i 40 paczek, więc wnioski są wstępne.

## Jak to powtórzyć

```powershell
.venv\Scripts\python -m adaptive_fusion.bank_data
.venv\Scripts\python -m adaptive_fusion.bank_check
```

Plik trzeba najpierw pobrać z UCI. Drugie polecenie potrzebuje tabel z `comparison_check`. Na komputerze z 12 wątkami trwa około 14 minut,
a z opcją `--seeds 1` około półtorej minuty. Tabele i wykresy zapisuje w `results/bank/client/` i `results/bank/economy/`.

| Element | Miejsce | Testy |
|---|---|---|
| kontrola, daty, paczki, okresy | `bank_data.py` | `tests/test_bank_data.py`: brakujące miesiące i zmiana roku; granice paczek; każdy rodzaj błędu w pliku; okres testowy domyślnie zamknięty |
| cechy | `bank_features.py` | `tests/test_bank_features.py`: kategorie tylko z uczenia; nieznana kategoria daje zera |
| sprawdzenie | `bank_check.py`, `bank_figures.py`, część wspólna: `real_check.py`, `real_figures.py`, `elec2_seed_check.py` | `tests/test_bank_check.py`: zmiana `duration`, `month` albo okresu testowego niczego nie zmienia; brak wycieku przy opóźnieniu 0 i 2; tabela korekty zgodna z główną |

Testy używają sztucznej tabeli, więc działają bez pobranego pliku.

## Źródło

Moro, S., Rita, P., Cortez, P. (2014). *Bank Marketing* [zbiór danych]. UCI Machine Learning Repository.
<https://doi.org/10.24432/C5K306>. Licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
