# Zbiór NBA

**Status: dane, cechy, podział i modele bazowe gotowe i przetestowane. Metody fuzji i absencje sprawdzone tylko na okresie
strojenia.** Sezony testowe (2022/23-2025/26) są pobrane i skontrolowane, ale nieużyte. Cech, podziału ani reguły dotyczącej
absencji nie potwierdziła jeszcze promotorka.

## Co to za dane

Jeden wiersz to jeden mecz sezonu zasadniczego NBA. **Etykieta 1** oznacza, że wygrał gospodarz, a 0, że gość. Mecze są
ułożone według daty, a w jednym dniu według numeru meczu (`GAME_ID`).

| Informacja | Wartość |
|---|---|
| Źródło | NBA.com, tabela LeagueGameLog i terminarz ScheduleLeagueV2, pobrane biblioteką `nba_api` 1.12.0 |
| Data pobrania | 25.12.2026 |
| Sezony | 2013/14-2025/26, tylko sezon zasadniczy |
| Pliki lokalne | `data/nba/`, poza Git; [sumy kontrolne](#pliki-i-sumy-kontrolne) |

**Statystyki pochodzą z NBA.com** i podlegają [warunkom tej strony](https://www.nba.com/termsofuse) (przeczytane 25.12.2026):

- statystyk wolno używać tylko do rzetelnego informowania w mediach albo prywatnie i niekomercyjnie, z wyraźnym podaniem NBA.com
  jako źródła (punkt 9),
- pobierać wolno na własny, niekomercyjny użytek (punkt 1).

Praca naukowa nie jest w tych punktach wymieniona, więc sposób pokazania wyników w pracy warto omówić z promotorką. Dlatego
danych nie ma w repozytorium, a przykład obliczeń niżej jest zmyślony.

## Kontrola danych

Polecenie `python -m adaptive_fusion.nba_data` pobiera brakujące pliki i sprawdza każdy sezon. Wypisuje wszystkie naruszenia
naraz. Dla sezonów testowych podaje tylko numer meczu i rodzaj błędu. Sprawdza, czy:

- każdy mecz ma dokładnie dwa wiersze, jednego gospodarza, jednego gościa i jednego zwycięzcę, który ma więcej punktów,
- w używanych kolumnach nie ma braków, a daty mieszczą się w sezonie,
- żaden mecz się nie powtarza, także pod innym numerem,
- w sezonie gra 30 zespołów,
- każdy mecz jest w tabeli graczy, a punkty graczy sumują się do punktów zespołu.

Zespoły i graczy łączymy po numerach (`TEAM_ID`, `PLAYER_ID`), bo nazwy się zmieniają. **Wszystkie sezony przeszły kontrolę**, ale
w sezonach testowych dopiero po uzupełnieniu gospodarza w 10 meczach, co opisuje następna część.

| Sezon | Mecze | Wiersze graczy | W tym z zerem minut |
|---|---|---|---|
| 2013/14 | 1230 | 25 618 | 162 |
| 2014/15 | 1230 | 25 981 | 153 |
| 2015/16 | 1230 | 26 078 | 103 |
| 2016/17 | 1230 | 26 139 | 94 |
| 2017/18 | 1230 | 26 107 | 107 |
| 2018/19 | 1230 | 26 101 | 90 |
| 2019/20 | 1059 | 22 393 | 81 |
| 2020/21 | 1080 | 23 054 | 84 |
| 2021/22 | 1230 | 26 039 | 84 |
| 2022/23-2025/26 | po 1230 | - | - |

Pełny sezon ma 1230 meczów. Mniej mają tylko 2019/20 i 2020/21. Wierszy z zerem minut jest w każdym sezonie mało, od 0,3% do
0,6%, i żaden sezon nie odstaje. Dlatego przyjmujemy, że gracz, który ma wiersz, grał.

## Znane wady danych

- **Dwóch gości w jednym meczu.** W 10 meczach testowych, po 5 w 2024/25 i 2025/26, oba wiersze mówią, że zespół jest gościem.
  To mecze na neutralnym terenie. Gospodarza bierzemy wtedy z terminarza NBA.com. We wszystkich pozostałych 2450 meczach tych
  dwóch sezonów terminarz zgadza się z tabelą meczów. Zapisujemy z niego tylko numer meczu i oba zespoły, bez wyniku. We
  wcześniejszych sezonach takich meczów nie ma.
- **Nietypowe sezony strojenia.** Koniec sezonu 2019/20 rozegrano na neutralnym terenie, a w 2020/21 liczba widzów była
  ograniczona. Gospodarze wygrywali rzadziej: 58,4% meczów w okresie uczenia i 54,6% w okresie strojenia. Ustawienia wybrane na
  takich sezonach mogą gorzej pasować do zwykłych.
- **Mało paczek.** Część oceniana ma 42 paczki, a na Elec2 miała 126. Przedziały są więc szerokie.

## Zasada braku wycieku

Prognoza meczu może korzystać **tylko z meczów z wcześniejszych dni** i z terminarza. Mecze z tego samego dnia są zabronione,
nawet jeśli skończyły się wcześniej. Mecze z wcześniejszych dni tej samej paczki są dozwolone.

Modele bazowe poznają więc wyniki codziennie, a metody fuzji dopiero po całej paczce.

Gdy etykiety są opóźnione o $k$ paczek (`label_delay`), mecz z paczki $b$ widzi tylko wyniki z paczek do $b - 1 - k$. Dni
odpoczynku i liczba rozegranych meczów pochodzą z terminarza, więc się nie zmieniają. Ostatnich $k$ paczek uczenia nie używają
wtedy ani modele, ani udział wygranych gospodarzy.

Nie używamy: żadnej statystyki prognozowanego meczu, bilansu podanego przy meczu, składów, kursów bukmacherskich i absencji.

## Cechy

Dziewięć cech na zespół, najpierw gospodarz (`home_`), potem gość (`away_`), razem 18. „Ostatnie 10” to 10 ostatnich
meczów zespołu, w razie potrzeby także z poprzedniego sezonu.

| Cecha | Wzór lub znaczenie |
|---|---|
| `season_win_share` | wygrane / mecze w tym sezonie przed tym dniem; przed pierwszym meczem: udział z poprzedniego sezonu |
| `form_win_share` | wygrane / mecze w ostatnich 10 |
| `form_point_difference` | średnia różnica punktów w ostatnich 10 |
| `form_points_scored` | $100 \cdot \sum \text{punkty zdobyte} / \sum \text{posiadania}$ w ostatnich 10 |
| `form_points_lost` | $100 \cdot \sum \text{punkty stracone} / \sum \text{posiadania}$ w ostatnich 10 |
| `previous_win_share` | udział wygranych w całym poprzednim sezonie |
| `rest_days` | dni od poprzedniego meczu, najwyżej 7; w pierwszym meczu sezonu też 7 |
| `played_yesterday` | 1, jeśli zespół grał dzień wcześniej, inaczej 0 |
| `games_played` | liczba meczów rozegranych w tym sezonie |

**Posiadania** to przybliżona liczba akcji w meczu. Dzięki nim szybko i wolno grające zespoły można porównać. Liczymy je
z rzutów z gry (FGA), rzutów wolnych (FTA), zbiórek w ataku (OREB) i strat (TOV), jako średnią z obu zespołów:

$$\text{posiadania} = \text{FGA} + 0{,}44 \cdot \text{FTA} - \text{OREB} + \text{TOV}$$

Sezon 2013/14 służy tylko do policzenia cech. Lista cech jest w `config/default.toml` (sekcja `[nba]`), a wzory w tabeli
`FEATURES` w `nba_features.py`.

### Przykład (zmyślone mecze)

Zespół A gra 31 października u siebie. W tym przykładzie formę liczymy z 3 meczów, a nie z 10.

| Data | Mecz A | Punkty A | Punkty rywala | Posiadania |
|---|---|---|---|---|
| poprzedni sezon | wygrana | 100 | 90 | 100 |
| poprzedni sezon | porażka | 100 | 110 | 90 |
| poprzedni sezon | wygrana | 105 | 95 | 95 |
| 28 października | wygrana | 120 | 100 | 110 |
| 30 października | porażka | 100 | 101 | 100 |

- Udział wygranych w sezonie: $1/2$. W poprzednim sezonie: $2/3$.
- Ostatnie 3 mecze to 105:95, 120:100 i 100:101. Udział wygranych: $2/3$. Średnia różnica: $(10 + 20 - 1)/3 = 9{,}67$.
- Punkty zdobyte na 100 posiadań: $100 \cdot 325 / 305 = 106{,}56$. Stracone: $100 \cdot 296 / 305 = 97{,}05$.
- Odpoczynek: 1 dzień, więc `played_yesterday` = 1. Rozegrane mecze: 2.

Ten sam przykład sprawdza test `test_every_feature_by_hand`.

## Podział

**Paczka** to kolejne całe dni, dodawane, aż będzie co najmniej 50 meczów. Paczka nie przekracza granicy sezonu, a ostatnia,
za mała, jest dołączana do poprzedniej. Paczki mają więc od 50 do 85 meczów. Numerujemy je od 0, od sezonu 2013/14.

| Okres | Sezony | Paczki | Liczba paczek | Mecze | Wygrane gospodarzy |
|---|---|---|---|---|---|
| historia do cech | 2013/14 | 0-22 | 23 | 1230 | - |
| uczenie | 2014/15-2018/19 | 23-137 | 115 | 6150 | 58,37% |
| w tym walidacja | 2018/19 | 115-137 | 23 | 1230 | 59,27% |
| strojenie, rozgrzewka | 2019/20 i początek 2020/21 | 138-157 | 20 | 1113 | 54,81% |
| strojenie, część oceniana | 2020/21-2021/22 | 158-199 | 42 | 2256 | 54,52% |
| test | 2022/23-2025/26 | od 200 | - | 4920 | nie podajemy |

Funkcja wczytująca domyślnie nie otwiera plików sezonów testowych. Wymagają jawnego `include_test=True`, a tego nie używa
jeszcze żadne polecenie.

Paczki mają różne wielkości, więc błąd, różnice i $\delta$ liczymy po meczach: każdy mecz liczy się raz. Ruch wag to zwykła
suma po paczkach.

## Punkty odniesienia

- **zawsze gospodarz**: tylko trafność,
- **lepszy bilans w tym sezonie**: wygra zespół z większym `season_win_share`, a przy remisie gospodarz; tylko trafność,
- **udział wygranych gospodarzy w uczeniu**: stałe prawdopodobieństwo 0,5837,
- **dotychczasowy udział klasy 1**: ten sam punkt co na Elec2, uaktualniany po każdej paczce,
- **udział wygranych gospodarzy w ostatnich 12 paczkach**: [prognoza bez modelu](METHOD.md#dodatki-do-opisu-wyników-na-danych-rzeczywistych). Dodana po obejrzeniu
  wyników strojenia, a przed użyciem danych testowych.

## Wyniki na okresie strojenia

Wszystkie liczby dotyczą paczek 158-199. Główną miarą jest Brier Score, dodatkowymi Log Loss i trafność przy progu 0,5. Główne
tabele pokazują ziarno 42 modeli bazowych, tak jak dla Elec2, a obok jest średnia z ziaren 42-51.

**To 42 paczki z dwóch nietypowych sezonów, więc przedziały są szerokie, a wnioski wstępne.**

### Modele bazowe

Ustawienia wybrano po Log Loss na sezonie 2018/19, po uczeniu na 2014/15-2017/18. Potem modele nauczono na całym okresie uczenia
i zamrożono.

| Model | Wybrane ustawienie | Na brzegu siatki |
|---|---|---|
| LR | `C` = 1 | - |
| RF | `min_samples_leaf` = 20, `max_features` = `sqrt` | `min_samples_leaf` |
| XGB | `max_depth` = 2, 100 drzew | `max_depth`, liczba drzew |
| MLP | 32 neurony, `alpha` = 1 | liczba neuronów, `alpha` |

| Prognoza bez korekty | Brier Score | Log Loss | Trafność | Średni Brier Score z 10 ziaren |
|---|---|---|---|---|
| LR | 0,2289 | 0,6506 | 62,4% | 0,2289 |
| RF | 0,2276 | 0,6470 | 62,5% | 0,2276 |
| XGB | 0,2287 | 0,6493 | 62,5% | 0,2287 |
| MLP | 0,2282 | 0,6492 | 62,2% | 0,2275 |
| zawsze gospodarz | - | - | 54,5% | - |
| lepszy bilans w tym sezonie | - | - | 62,1% | - |
| udział wygranych gospodarzy w uczeniu | 0,2494 | 0,6921 | 54,5% | - |
| dotychczasowy udział klasy 1 | 0,2488 | 0,6908 | 54,5% | - |
| udział klasy 1 w ostatnich 12 paczkach | 0,2483 | - | - | - |

Pojedynczy model wybrany z góry to MLP. Z korektą jest on też najlepszy po fakcie. Bez korekty najlepszy jest RF. Żaden model
nie ma błędu poniżej 0,20, który kazałby szukać wycieku.

### Metody fuzji

\* Ustawienia z NBA wybrano i oceniono na tych samych paczkach, więc te błędy są lekko zaniżone. Ustawień z danych syntetycznych
nie dobierano na NBA.

† Te metody uczą się raz, na rozgrzewce (paczki 138-157).

„Oba” oznacza, że ustawienie najdokładniejsze jest też najspokojniejsze. Różnica to Brier Score minus Brier Score
najdokładniejszego stałego kroku, razy 1000 (minus: mniejszy błąd). W nawiasie jest **przybliżony** przedział 95% z losowania
bloków po 5 paczek. Dwie ostatnie kolumny to średnie z 10 ziaren, przy tych samych ustawieniach metod.

| Metoda | Ustawienie wybrane na | Ustawienie | Brier Score | Log Loss | Trafność | Ruch wag | Różnica x 1000 | Średni Brier Score | Średni ruch wag |
|---|---|---|---|---|---|---|---|---|---|
| stały krok | NBA*, oba | krok 1%, okno 32 | 0,2256 | 0,6427 | 63,4% | 0,16 | punkt odniesienia | 0,2253 | 0,19 |
| stały krok | syntetyczne, najdokładniejsze | krok 10%, okno 2 | 0,2259 | 0,6432 | 63,5% | 7,24 | 0,26 [0,08; 0,45] | 0,2255 | 7,10 |
| stały krok | syntetyczne, najspokojniejsze | krok 10%, okno 8 | 0,2258 | 0,6432 | 63,7% | 2,67 | 0,25 [-0,01; 0,53] | 0,2252 | 2,39 |
| stacking† | NBA*, najdokładniejsze | wejście logity, C 0,01 | 0,2256 | 0,6427 | 63,4% | - | 0,01 [-0,16; 0,16] | 0,2254 | - |
| stacking† | syntetyczne, najdokładniejsze | wejście logity, C 0,01 | 0,2256 | 0,6427 | 63,4% | - | 0,01 [-0,16; 0,16] | 0,2254 | - |
| ważenie według straty | NBA*, najdokładniejsze | okno 32, potęga 10 | 0,2256 | 0,6427 | 63,3% | 0,14 | 0,02 [-0,10; 0,12] | 0,2254 | 0,15 |
| ważenie według straty | syntetyczne, najdokładniejsze | okno 8, potęga 80 | 0,2259 | 0,6432 | 63,5% | 4,09 | 0,27 [0,18; 0,42] | 0,2255 | 4,25 |
| DMA | NBA*, najdokładniejsze | zapominanie 0,5, przełączanie nie | 0,2257 | 0,6429 | 63,3% | 5,29 | 0,08 [-0,06; 0,21] | 0,2254 | 5,52 |
| DMA | NBA*, najspokojniejsze | zapominanie 1, przełączanie nie | 0,2261 | 0,6435 | 63,3% | 3,18 | 0,46 [-0,28; 1,30] | 0,2260 | 2,96 |
| DMA | syntetyczne, najdokładniejsze | zapominanie 0,9, przełączanie nie | 0,2261 | 0,6437 | 63,8% | 6,69 | 0,52 [0,09; 1,08] | 0,2259 | 7,37 |
| DMA | syntetyczne, najspokojniejsze | zapominanie 1, przełączanie nie | 0,2261 | 0,6435 | 63,3% | 3,18 | 0,46 [-0,28; 1,30] | 0,2260 | 2,96 |
| QP-Bayes | NBA*, najdokładniejsze | r 0,00001, s0 0,01 | 0,2257 | 0,6428 | 63,4% | 0,36 | 0,05 [-0,03; 0,11] | 0,2254 | 0,38 |
| QP-Bayes | NBA*, najspokojniejsze | r 0, s0 0,01 | 0,2257 | 0,6428 | 63,4% | 0,35 | 0,06 [-0,02; 0,10] | 0,2254 | 0,36 |
| QP-Bayes | syntetyczne, najdokładniejsze | r 0,01, s0 0,1 | 0,2259 | 0,6433 | 63,6% | 5,78 | 0,26 [-0,05; 0,56] | 0,2253 | 5,45 |
| QP-Bayes | syntetyczne, najspokojniejsze | r 0,003, s0 0,1 | 0,2259 | 0,6432 | 63,6% | 3,56 | 0,25 [0,02; 0,49] | 0,2253 | 3,39 |
| QP-Bayes, wagi nie widzą korekty | NBA*, najdokładniejsze | r 0,0001, s0 0,01 | 0,2256 | 0,6427 | 63,6% | 0,53 | 0,03 [-0,05; 0,08] | 0,2253 | 0,56 |
| QP-Bayes, wagi nie widzą korekty | NBA*, najspokojniejsze | r 0, s0 0,01 | 0,2256 | 0,6428 | 63,4% | 0,38 | 0,04 [-0,03; 0,08] | 0,2254 | 0,39 |
| QP-Bayes, wagi nie widzą korekty | syntetyczne, oba | r 0,01, s0 0,1 | 0,2258 | 0,6431 | 63,5% | 6,23 | 0,17 [-0,20; 0,50] | 0,2252 | 5,53 |
| BOA | NBA*, najdokładniejsze | zapominanie 0,02, stały udział 0,02 | 0,2259 | 0,6434 | 63,8% | 3,42 | 0,33 [0,11; 0,64] | 0,2256 | 3,58 |
| BOA | NBA*, najspokojniejsze | zapominanie 0, stały udział 0,02 | 0,2259 | 0,6434 | 63,8% | 2,85 | 0,34 [0,08; 0,68] | 0,2256 | 2,99 |
| BOA | syntetyczne, najdokładniejsze | zapominanie 0,05, stały udział 0,02 | 0,2259 | 0,6434 | 63,6% | 4,29 | 0,34 [0,15; 0,63] | 0,2255 | 4,39 |
| BOA | syntetyczne, najspokojniejsze | zapominanie 0,05, stały udział 0 | 0,2260 | 0,6434 | 63,6% | 4,37 | 0,35 [0,15; 0,65] | 0,2255 | 4,47 |
| równe wagi | bez strojenia | - | 0,2256 | 0,6427 | 63,3% | 0,00 | 0,01 [-0,14; 0,13] | 0,2254 | 0,00 |
| stałe zoptymalizowane wagi† | bez strojenia | - | 0,2257 | 0,6429 | 63,6% | 0,00 | 0,15 [-0,24; 0,55] | 0,2257 | 0,00 |
| LR | bez strojenia | - | 0,2270 | 0,6459 | 62,6% | 0,00 | 1,40 [-0,27; 2,85] | 0,2270 | 0,00 |
| RF | bez strojenia | - | 0,2261 | 0,6436 | 63,3% | 0,00 | 0,49 [-0,37; 1,45] | 0,2260 | 0,00 |
| XGB | bez strojenia | - | 0,2269 | 0,6453 | 63,0% | 0,00 | 1,30 [0,24; 2,16] | 0,2269 | 0,00 |
| MLP (wybrany z góry, najlepszy po fakcie) | bez strojenia | - | 0,2259 | 0,6436 | 62,8% | 0,00 | 0,34 [-0,40; 1,28] | 0,2253 | 0,00 |

**Metody prawie się nie różnią.** Poza LR i XGB błąd każdej jest większy od błędu stałego kroku o mniej niż 1 $\delta$.

**Margines $\delta$ (tymczasowy)** wynosi **0,0006768**. Zdecydowało 0,3% błędu równych wag, bo zysk stałego kroku względem nich
jest prawie zerowy (0,000012).

**Brzegi siatek.** Na brzegu leżą: stały krok (krok 1%, okno 32), ważenie według straty (okno 32, potęga 10) i DMA (zapominanie
0,5). Siatek nie poszerzamy. Wszystkie dopasowania stackingu się zbiegły.

**Korekta** zmniejsza błąd równych wag z 0,2273 do 0,2256, a stałego kroku tak samo.

### Odpowiedzi

**1. Czy modele bazowe są lepsze od punktów odniesienia?**

- **Od stałych prognoz: tak.** Brier Score jest mniejszy o 0,020-0,022, a wszystkie przedziały leżą poniżej zera. Tak jest w 10 z 10
  ziaren.
- **Od udziału klasy 1 w ostatnich 12 paczkach: tak**, wszystkie modele z korektą, równe wagi z korektą i najlepszy stały krok z korektą, w 10
  z 10 ziaren. Tabela pokazuje błąd metody minus błąd tej prognozy (0,2483), x 1000, ze wspólnym przedziałem z 10 ziaren:

| Metoda z korektą | Różnica x 1000 | Wyraźnie lepsza w |
|---|---|---|
| LR | -21,28 [-25,88; -17,14] | 10 z 10 |
| RF | -22,28 [-27,91; -16,61] | 10 z 10 |
| XGB | -21,36 [-26,68; -16,38] | 10 z 10 |
| MLP | -22,97 [-28,17; -17,42] | 10 z 10 |
| równe wagi | -22,91 [-28,21; -17,73] | 10 z 10 |
| najlepszy stały krok | -23,10 [-28,58; -17,64] | 10 z 10 |

- **Od zasady „zawsze gospodarz”: tak**, trafność jest większa o około 8 punktów procentowych.
- **Od zasady „lepszy bilans”: nie widać tego.** Trafność jest większa tylko o 0,1-0,4 punktu procentowego, a przedziały zawierają
  zero. Modele dają jednak prawdopodobieństwo, a ta zasada tylko nazwę zwycięzcy.

**2. Czy zmienianie wag było potrzebne? Nie wykazano tego.** [Zasada](METHOD.md#kiedy-zmienianie-wag-było-potrzebne) wymaga, żeby stały
krok był wyraźnie lepszy i od stałych zoptymalizowanych wag, i od równych wag. Dla głównego ziarna nie jest spełniony żaden warunek.
Różnice to błąd najlepszego stałego kroku minus błąd drugiej metody, x 1000:

| Porównanie | Bloki po 5 | Bloki po 3 | Bloki po 10 |
|---|---|---|---|
| ze stałymi zoptymalizowanymi wagami | -0,15 [-0,55; 0,24] | -0,15 [-0,55; 0,23] | -0,15 [-0,40; 0,21] |
| z równymi wagami | -0,01 [-0,13; 0,14] | -0,01 [-0,13; 0,13] | -0,01 [-0,11; 0,11] |

**Jeden werdykt z 10 ziaren** (najlepszy stały krok wybrany od nowa dla każdego ziarna, wspólny przedział, bloki po 5):

| Porównanie | Różnica x 1000 | Czy wyraźna |
|---|---|---|
| ze stałymi zoptymalizowanymi wagami | -0,52 [-0,80; -0,11] | tak |
| z równymi wagami | -0,19 [-0,44; 0,16] | nie |

- **Nowa zasada: nie wykazano, że zmienianie wag było potrzebne.** Starsza zasada daje dla tego samego przedziału „tak”, bo nie wymaga
  porównania z równymi wagami.
- Tak samo jest przy blokach po 3 i po 10 oraz przy zwykłej średniej po paczkach.

**Osobno liczone ziarna też nie dają „tak” według nowej zasady, w 10 z 10 przypadków.** Zaostrzono ją po obejrzeniu
tych wyników, ale przed użyciem sezonów testowych. Starsza, bez porównania z równymi wagami, zależała od ziarna:

| Liczba ziaren z odpowiedzią „tak” | Nowa zasada | Starsza zasada |
|---|---|---|
| najlepszy stały krok wybrany od nowa dla każdego ziarna | 0 z 10 | 6 z 10 |
| stały krok 1%, okno 32 | 0 z 10 | 5 z 10 |

**Skąd ta różnica.** Stałe zoptymalizowane wagi uczą się tylko na 20 paczkach i w każdym z 10 ziaren mają większy błąd niż równe wagi
(o 0,10-0,66 tysięcznych). Stały krok wygrywał więc z wagami źle dobranymi. Od równych wag nie jest wyraźnie lepszy w żadnym ziarnie:
różnice dla kroku wybranego od nowa to od -0,33 do 0,11 tysięcznych, a każdy przedział zawiera zero.

**3. Czy ustawienia z danych syntetycznych są tu dobre? Tak.** Tracą do najlepszych ustawień tej samej metody mniej niż
1 $\delta$, najwięcej DMA (0,6 $\delta$). W ziarnach 42-51 mieszczą się w tej granicy zawsze, poza DMA: najdokładniejsze ustawienie
w 9, a najspokojniejsze w 6 z 10 ziaren. To łatwy sprawdzian, bo prawie wszystkie ustawienia dają tu podobny błąd. Poruszają one
jednak wagami dużo mocniej: stały krok 7,24 albo 2,67 zamiast 0,16.

**4. Czy absencje to dryf, czy szum? Nie da się rozstrzygnąć**, w 10 z 10 ziaren. Szczegóły są [niżej](#wyniki).

### Ziarna modeli bazowych

- RF i MLP zależą od ziarna, a LR i XGB nie. Największy rozrzut ma MLP bez korekty: odchylenie 0,0015, czyli 2,2 $\delta$.
- Odchylenie błędu stałego kroku między ziarnami to 0,3 $\delta$.
- Walidacja wybiera te same ustawienia modeli w 8 z 10 ziaren, licząc ziarno 42.
- Dane są za każdym razem te same, więc zgodność ziaren nie znaczy, że wynik powtórzy się na innych sezonach.

### Co to znaczy dla bramki

- NBA to na razie przypadek, w którym bramka powinna **nie szkodzić**: zmienianie wag nie daje wyraźnego zysku.
- Najspokojniejszy stały krok ma ruch wag 0,16, więc warunek stabilności wymagałby od bramki najwyżej 0,13. To bardzo trudne.

### Ograniczenia

- Okna metod i korekty przechodzą przez przerwę między sezonami. W nowym sezonie zespoły są inne, a okno nadal zawiera stare mecze.
- Na początku okresu strojenia historia jest krótsza niż okno. Metody używają wtedy tego, co jest.
- Ustawienia metod wybrano na tych samych paczkach, na których je oceniono.

## Absencje: dryf czy szum?

### Pytanie

Kontuzje i odpoczynek graczy zmieniają siłę zespołów. Fuzja może na tym zyskać tylko wtedy, gdy absencje zmieniają się
**powoli** i przy tym zmieniają **kolejność modeli**. Wtedy wagi zdążą się dostosować. Jeśli absencje zmieniają się
z meczu na mecz, są dla fuzji szumem.

### Indeks absencji

Dla gracza $j$ liczymy $m_j$, czyli jego udział w minutach zespołu w ostatnich 10 meczach tego sezonu przed dniem meczu.
**Indeks** zespołu w meczu to suma $m_j$ graczy, którzy w tym meczu nie zagrali:

$$I = \sum_{j \text{ nie grał}} m_j$$

Wartość 0 oznacza, że zagrali wszyscy, a 0,3, że zabrakło graczy, którzy grali ostatnio 30% minut. Gdy zespół ma za sobą mniej
niż 5 meczów sezonu, indeksu nie ma. Indeks meczu to średnia indeksów obu zespołów.

**Przykład (zmyślony).** W ostatnich meczach gracz P grał 100, 40 i 100 minut, a cały zespół 720. Jeśli P nie zagra, indeks
wynosi $240/720 = 0{,}33$. Nowy gracz, który dołączył w ostatnim meczu na 50 minut, ma $m = 50/720 = 0{,}07$.

**Indeks jest znany dopiero po meczu**, bo wymaga listy graczy, którzy zagrali. Dlatego nie widzi go żaden model ani żadna metoda
fuzji: tabela graczy jest wczytywana dopiero po policzeniu wszystkich prognoz.

Indeks nie mówi, **dlaczego** gracz nie zagrał. To nie jest miara kontuzji.

### Reguła odpowiedzi

**To reguła autora pracy, a nie z literatury. Zapisano ją przed obejrzeniem wyników.** Dotyczy tylko zmian **wewnątrz sezonów**.
Sprawdzamy trzy znaki:

1. Średnie paczek różnią się bardziej niż przez przypadek: ich wariancja wokół średniej sezonu jest większa niż po tasowaniu
   meczów między paczkami tego samego sezonu ($p < 0{,}05$).
2. Sąsiednie paczki są podobne: ich autokorelacja po odjęciu średniej sezonu jest większa niż po tasowaniu ($p < 0{,}05$).
3. Kolejność modeli wyraźnie się zmienia: dla co najmniej jednej pary modeli różnica Brier Score ma w dwóch grupach meczów
   przeciwne znaki, a oba przedziały 95% omijają zero. Grupy to trzy równe części meczów ocenianych, ułożonych według większego
   z indeksów obu zespołów.

| Spełnione znaki | Odpowiedź |
|---|---|
| wszystkie trzy | wyniki zgodne z dryfem |
| żaden | nie widać dryfu, wygląda to na szum |
| jeden albo dwa | nie da się rozstrzygnąć |

- Tasujemy 1000 razy. Każda paczka zachowuje swoją liczbę meczów ze znanym indeksem.
- $p$ to udział tasowań z wynikiem co najmniej takim jak w danych, przy czym prawdziwa kolejność liczy się jako jedno z tasowań.
- **Paczek jest mało, więc brak istotności nie dowodzi szumu.**
- Zmianę poziomu absencji **między sezonami** opisujemy osobno, jako możliwy powolny dryf. Odpowiedź „szum” go nie wyklucza.

### Wyniki

**To opis, a nie dowód.** Zmiany w czasie liczymy na sezonach uczenia i strojenia, a błędy na 2152 meczach ocenianych, w których
znamy indeks obu zespołów.

**Znak 1: spełniony.** Wariancja średnich paczek wokół średniej sezonu to 0,00088, a po tasowaniu średnio 0,00010 ($p = 0{,}001$,
czyli najmniejsze możliwe przy 1000 tasowań).

**Znak 2: spełniony.** Autokorelacja sąsiednich paczek po odjęciu średniej sezonu to 0,69, a po tasowaniu średnio -0,05
($p = 0{,}001$). Bez odejmowania średniej wynosi 0,83.

**Znak 3: niespełniony.** W żadnej parze modeli kolejność nie zmienia się wyraźnie. Wszystkie 18 przedziałów zawiera zero:

| Grupa | Większy z indeksów | Mecze | Stały krok | Równe wagi | LR | RF | XGB | MLP |
|---|---|---|---|---|---|---|---|---|
| mało absencji | do 0,17 | 718 | 0,2217 [0,2130; 0,2299] | 0,2216 [0,2131; 0,2299] | 0,2207 | 0,2211 | 0,2224 | 0,2196 |
| średnio | 0,17-0,26 | 717 | 0,2275 [0,2164; 0,2445] | 0,2274 [0,2163; 0,2441] | 0,2306 | 0,2324 | 0,2332 | 0,2306 |
| dużo absencji | od 0,26 | 717 | 0,2247 [0,2133; 0,2332] | 0,2248 [0,2135; 0,2333] | 0,2301 | 0,2266 | 0,2278 | 0,2298 |

**Odpowiedź według reguły: nie da się rozstrzygnąć.** Absencje wyraźnie zmieniają się wewnątrz sezonów i sąsiednie paczki są do
siebie podobne. Nie widać jednak, żeby zmieniały kolejność modeli, a tylko wtedy fuzja miałaby na czym zyskać.

**Pozostałe wyniki:**

- **Kierunek jest zgodny z oczekiwaniem.** Im więcej brakuje gospodarzom w porównaniu z gośćmi, tym rzadziej wygrywają, niż
  zapowiadała prognoza: korelacja rang -0,08 [-0,11; -0,03]. Gdy więcej brakuje gościom, gospodarze wygrywają o 5,1 punktu
  procentowego częściej, niż mówi prognoza [1,6; 7,8]. Gdy więcej brakuje gospodarzom, o 6,5 punktu rzadziej [3,2; 9,4]. Absencje
  niosą więc informację, której modele nie mają.
- **Błąd nie rośnie wyraźnie z absencjami.** Korelacja rang między średnim indeksem paczki a błędem równych wag to -0,16
  [-0,41; 0,21].
- **Przy większych absencjach stały krok porusza wagami słabiej, a nie mocniej**: -0,58 [-0,79; -0,18]. Przyczyny nie znamy. Cały ruch
  wag jest tu bardzo mały (0,16), więc nie ma to praktycznego znaczenia.
- **Indeks jednego zespołu** ma autokorelację 0,45 z następnym meczem, 0,12 po 5 meczach i 0,01 po 10. Część tej zależności jest
  wbudowana, bo okna 10 meczów się nakładają.

**Zmiana między sezonami, czyli możliwy powolny dryf.** Średni indeks rośnie od sezonu 2015/16:

| Sezon | 2014/15 | 2015/16 | 2016/17 | 2017/18 | 2018/19 | 2019/20 | 2020/21 | 2021/22 |
|---|---|---|---|---|---|---|---|---|
| Średni indeks | 0,120 | 0,108 | 0,116 | 0,123 | 0,130 | 0,143 | 0,166 | 0,181 |

Reguła tej zmiany nie ocenia. Największą średnią paczki, 0,33, ma paczka 186 (23-30 grudnia 2021).

W jednorazowym rachunku, którego nie ma w repozytorium, znaki 1 i 2 były spełnione także bez sezonu 2021/22 i na samym
okresie uczenia. Ujemny związek z ruchem wag był widoczny w obu ocenianych sezonach osobno.

### Ograniczenia analizy absencji

- **Indeks pokazuje tylko świeże absencje.** Gracz, którego nie ma dłużej niż 10 meczów, wypada z okna i przestaje się liczyć.
- Gracz sprzedany do innego zespołu liczy się w starym zespole jak nieobecny, dopóki nie wypadnie z okna.
- Jedna absencja dotyczy jednego zespołu, a paczka obejmuje całą ligę.
- Ten sam zespół gra w paczce 3-4 razy, a tasowanie traktuje mecze jak niezależne. Znaki 1 i 2 mogą więc częściowo pochodzić
  z dłuższych absencji w pojedynczych zespołach, a nie ze wspólnej zmiany w całej lidze.
- Absencji nie dodajemy do cech, niezależnie od wyniku. Dwa dalsze kroki są [zaplanowane](ROADMAP.md#końcowe-eksperymenty-na-nba-dwa-dodatkowe-kroki).

## Jak to powtórzyć

```powershell
.venv\Scripts\python -m adaptive_fusion.nba_data
.venv\Scripts\python -m adaptive_fusion.nba_check
```

Drugie polecenie potrzebuje tabel z `comparison_check`. Na komputerze z 12 wątkami trwa około 5 minut, a z opcją `--seeds 1`
niecałą minutę. Tabele i wykresy zapisuje w `results/nba/`.

| Element | Miejsce | Testy |
|---|---|---|
| pobieranie, kontrola, paczki, okresy | `nba_data.py` | `tests/test_nba_data.py`: każdy rodzaj błędu; granice paczek; pliki testowe pozostają zamknięte |
| cechy | `nba_features.py` | `tests/test_nba_features.py`: ręczny przykład; wyciek przy opóźnieniu 0 i 2; początek sezonu |
| absencje | `nba_absences.py` | `tests/test_nba_absences.py`: ręczny przykład indeksu; dryf i szum na sztucznych danych; reguła odpowiedzi |
| sprawdzenie | `nba_check.py`, `nba_figures.py`, część wspólna z Elec2: `real_check.py`, `real_figures.py` | `tests/test_nba_check.py`: zmiana sezonów testowych niczego nie zmienia; zmiana tabeli graczy nie zmienia prognoz ani wag |

Testy używają zmyślonej ligi, więc działają bez internetu i bez pobranych plików.

## Pliki i sumy kontrolne

Wszystkie pliki pobrano 25.12.2026 biblioteką `nba_api` 1.12.0. `T` to wiersze zespołów, `P` wiersze graczy, a `S` terminarz.

| Plik | SHA-256 |
|---|---|
| `2013-14_P.csv` | `2332b58a0e6f22fdf404b2c32cd830ad9d61735537c366d6ecb205082db45271` |
| `2013-14_T.csv` | `4f730f97a703926283fdcc677d0d26712f2a11239caf2a58f2ebb760a5256e72` |
| `2014-15_P.csv` | `945ed02eda415374447c9c34363441147c71ce88655d2eadd08233c6ed76401e` |
| `2014-15_T.csv` | `aac420986a0730301a72a697aa2e57847c0f2d5ed07496addac533c151e199a8` |
| `2015-16_P.csv` | `01fd672fbe8744a2a6bfb29596f70570118055c30169705674d9994bc8536f26` |
| `2015-16_T.csv` | `d112f8a1661e49646474f6b2f8d3d96f874950e25ff05e2b582e11daec8a3a4b` |
| `2016-17_P.csv` | `f8c5453badebc4b8146c4065af0032254f1c7cbc6f95341fae4eed95bb254c43` |
| `2016-17_T.csv` | `7f822d52df4799bc362dff0733126c734bc174f44b108c6caf3925e874904e66` |
| `2017-18_P.csv` | `dcb8946e0f63f5b877bc95c2835b32cd209a40ce1d31368489572cb1202bf33b` |
| `2017-18_T.csv` | `4bea7df4c72dce565ea467872a87be9aece0bdfa6d9a0b5d7edb8b39520f9718` |
| `2018-19_P.csv` | `95ced19fd44b1776c71ae8deb05dd4813a2fe2481d6f1df98cf452fec661a733` |
| `2018-19_T.csv` | `5ec1ebfec90bdb096ae0d71dad00c3c6b34f5d52fd453b0e05cbd18abaef59af` |
| `2019-20_P.csv` | `f24c8db58f20e1564ed4d3cf211c0ff3fab6103932a1301ca343db2dd6b8e056` |
| `2019-20_T.csv` | `f7f49fb2f578f04bcf05c2dc26fa9e9fff83fd04faca5f44ed4d46802f317c72` |
| `2020-21_P.csv` | `17a3409b0b89709ac0e549bdc23dba2762ccfc8a5981376adaba1c568028ad95` |
| `2020-21_T.csv` | `bccd9a4f49506756fe3f1742dc5fae4402fa58fc1230ff3614e0b02c91f60c71` |
| `2021-22_P.csv` | `b2f6502eb14734ab0712f0e81d5a50713854c7affca34d1915267eb95b054d93` |
| `2021-22_T.csv` | `67a0d58280f0fff10174a63ea17cd454961a7e4c1c769f65554eb8c72aaf71cc` |
| `2022-23_P.csv` | `ef7c7f5482376013443dd80c6f18de0cbcaee2004b1e64190b8cbb532ba7e376` |
| `2022-23_T.csv` | `ad735e40a9d6747f9b4a141e49a326410a56d039ac527261e4c2d8b6cf83f86d` |
| `2023-24_P.csv` | `6975f66670ffcadaa60cae84a7065bfdb7a72dde0c2ed168e7e9e9193ae45742` |
| `2023-24_T.csv` | `37502b44a2bafa0010691b0d260352a2db7131f946b5516f84a6af8fa154d60c` |
| `2024-25_P.csv` | `684ad12c8a455f29b34ceb5feedec045ad3ee0d589c3093104a2b5446669ac6c` |
| `2024-25_S.csv` | `fc465ac2ca9997667e80712c32e385a538efda1049e272ba09061d2692c76b02` |
| `2024-25_T.csv` | `dcb7671964d21a68fe1c89d9185e41ee8b8e74be80bcb685a244205acebbd891` |
| `2025-26_P.csv` | `1725a9259d18c1115bebd55f1575313ae56b9c6f46a907f8c3fa5f778723de2c` |
| `2025-26_S.csv` | `fa2c044cff5e89b0be18b8c1f7654eaf6e536fd13663e8f2459be1cefa244ef1` |
| `2025-26_T.csv` | `f0a8354c569ae5291f6cee6845831b953e4bd1a49f9f5b1d74babc0f0806a2f9` |
