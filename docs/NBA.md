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
- **dotychczasowy udział klasy 1**: ten sam punkt co na Elec2, uaktualniany po każdej paczce.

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
