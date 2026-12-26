# adaptive-fusion

Projekt pracy magisterskiej: algorytm, który łączy prawdopodobieństwa zwracane przez kilka
klasyfikatorów binarnych i dostosowuje ich wagi, gdy dane zmieniają się w czasie.

## Status

**Gotowe są rama do oceny metod, dane syntetyczne, modele bazowe, korekta kalibracji, stały krok, pięć metod
porównawczych i trzy zbiory rzeczywiste: Elec2, NBA i Bank Marketing. Autorskiego algorytmu z bramką jeszcze nie ma.**

| Element | Stan |
|---|---|
| Pętla czasowa: najpierw predykcja, potem etykiety, na końcu zmiana wag | zaimplementowana i przetestowana |
| Testy, że predykcja nie korzysta z etykiet z przyszłości | zaimplementowane |
| Punkty odniesienia: pojedyncze modele, równe wagi, stałe zoptymalizowane wagi, udział klasy 1 | zaimplementowane i przetestowane |
| Korekta kalibracji (skalowanie Platta po połączeniu modeli) | zaimplementowana i przetestowana |
| Stały krok: wagi przesuwane zawsze o tę samą część drogi | zaimplementowany i przetestowany |
| Metody porównawcze: stacking, ważenie według straty, DMA, QP-Bayes, BOA | zaimplementowane i przetestowane |
| Brier Score, Log Loss, nadwyżka błędu i miara zmienności wag | zaimplementowane |
| Dane syntetyczne: osiem scenariuszy ze znaną zmianą i prawdziwym prawdopodobieństwem | zaimplementowane i przetestowane |
| Podział w czasie na uczenie, strojenie i test | zaimplementowany i przetestowany |
| Modele bazowe: regresja logistyczna, Random Forest, XGBoost, MLP | zaimplementowane i przetestowane, uczone na danych syntetycznych i na trzech zbiorach rzeczywistych |
| Sprawdzenie, czy po zmianie relacji najlepszy jest inny model | [potwierdzone](docs/METHOD.md#sprawdzenie-czy-wagi-mają-na-co-reagować) na 10 ziarnach rozwojowych |
| Sprawdzenie, czy mieszanka modeli bywa lepsza od najlepszego modelu | [potwierdzone](docs/METHOD.md#sprawdzenie-czy-mieszanka-modeli-jest-lepsza-od-najlepszego-modelu) w scenariuszu `concept_partial` na 10 ziarnach rozwojowych |
| Sprawdzenie, czy zmienianie wag się opłaca | [na 10 ziarnach rozwojowych](docs/METHOD.md#sprawdzenie-czy-zmienianie-wag-się-opłaca): tak, gdy zmienia się relacja między cechami a etykietą; nie, gdy najlepszy model pozostaje ten sam |
| Porównanie stałego kroku z tymi metodami | [na 10 ziarnach rozwojowych](docs/METHOD.md#sprawdzenie-stały-krok-na-tle-metod-porównawczych): DMA i QP-Bayes mają wyraźnie mniejszy średni błąd, o 4-5%; BOA i ważenie według straty nie różnią się wyraźnie; stacking jest gorszy. **Zastrzeżenie do DMA:** `no_drift` i `unused_feature` dają te same liczby, więc spokojny przypadek liczy się podwójnie. Liczony raz (siedem scenariuszy), przy tych samych ustawieniach metod, bez ponownego strojenia, daje dla DMA [brak wyraźnej różnicy](docs/METHOD.md#spokojny-przypadek-liczy-się-podwójnie). W końcowych eksperymentach [zawsze podamy oba wyniki](docs/METHOD.md#dane-syntetyczne-1) |
| Algorytm adaptacyjny z bramką | tylko [opis](docs/METHOD.md), wersja robocza |
| Strojenie metod fuzji | wykonane dla stałego kroku i metod porównawczych na danych syntetycznych i na okresach strojenia Elec2, NBA i Bank Marketing; dla bramki tylko [zasady](docs/METHOD.md#zasady-strojenia) |
| Zbiór Elec2: pobieranie, kontrola danych, dwie wersje cech bez wycieku, podział | zaimplementowane i przetestowane, [opis](docs/ELEC2.md) |
| Metody na Elec2 | [tylko na okresie strojenia](docs/ELEC2.md#wyniki-na-okresie-strojenia): z cechami „relative” modele bazowe mają mniejszy błąd niż prognoza z poprzedniej etykiety, a potrzeby zmieniania wag nie wykazano; z cechami „levels” modele z nią przegrywają, a zmienianie wag było potrzebne; te odpowiedzi prawie nie zależą od [ziarna modeli bazowych](docs/ELEC2.md#odporność-na-ziarno-modeli-bazowych), ale wielkości różnic tak; okres testowy nieużyty |
| Zbiór NBA: pobieranie, kontrola danych, cechy bez wycieku, paczki z całych dni, podział | zaimplementowane i przetestowane, [opis](docs/NBA.md) |
| Metody na NBA | [tylko na okresie strojenia](docs/NBA.md#wyniki-na-okresie-strojenia): modele bazowe mają mniejszy błąd niż stałe prognozy, ale nie trafiają wyraźnie częściej niż zasada „wygra zespół z lepszym bilansem”; nie wykazano, że [zmienianie wag](docs/NBA.md#odpowiedzi) było potrzebne; nie da się rozstrzygnąć, czy [absencje graczy](docs/NBA.md#absencje-dryf-czy-szum) to dryf, czy szum; sezony testowe nieużyte |
| Zbiór Bank Marketing: kontrola danych, odtworzenie dat, dwie wersje cech, paczki z całych dni, podział | zaimplementowane i przetestowane, [opis](docs/BANK.md) |
| Metody na Bank Marketing | [tylko na okresie strojenia](docs/BANK.md#wyniki-na-okresie-strojenia): bez korekty modele bazowe na ogół nie wygrywają ze stałymi prognozami; z korektą równe wagi i stały krok są trochę lepsze także od samego śledzenia udziału „tak”; korekta daje 94-95% zysku, gdy dodajemy ją przed wagami, a 94% („client”) i 66% („economy”), gdy po nich; z główną wersją cech, „client”, nie wykazano, że zmienianie wag było potrzebne, a z wersją „economy” było, ale zysk jest mały; okres testowy nieużyty |
| Jeden werdykt z 10 ziaren: czy zmienianie wag było potrzebne | [zaimplementowany i policzony](docs/METHOD.md#kiedy-zmienianie-wag-było-potrzebne) dla trzech zbiorów rzeczywistych |
| Pozostałe dane rzeczywiste (BAF) | brak |
| Wyniki końcowych eksperymentów | brak |

Kolejne etapy opisuje [roadmapa](docs/ROADMAP.md).

## Zbiory danych

| Zbiór | Rola | Stan |
|---|---|---|
| dane syntetyczne | główny | gotowy; metody sprawdzone na ziarnach rozwojowych |
| Elec2 | główny | gotowy; metody sprawdzone na okresie strojenia |
| NBA | główny | gotowy; metody sprawdzone na okresie strojenia |
| Bank Marketing | opcjonalny | gotowy; metody sprawdzone na okresie strojenia |
| BAF, z sześciu wariantów rozważane dwa: Base i V | opcjonalny | nierozpoczęty |

Podziału na zbiory główne i opcjonalne nie potwierdziła jeszcze promotorka.

## Wymagania

- Windows z terminalem PowerShell
- Python 3.13
- Git

## Instalacja

Pobierz repozytorium (jeśli jest prywatne, potrzebne jest konto GitHub z dostępem) i przejdź do
jego katalogu:

```powershell
git clone https://github.com/jamurica/adaptive-fusion.git
cd adaptive-fusion
```

Utwórz środowisko wirtualne, czyli osobny katalog `.venv` na biblioteki tego projektu:

```powershell
py -3.13 -m venv .venv
```

Zainstaluj projekt razem z narzędziami do testów:

```powershell
.venv\Scripts\python -m pip install -e ".[dev]"
```

Opcja `-e` sprawia, że zmiany w kodzie działają od razu, bez ponownej instalacji.
Środowiska nie trzeba aktywować, bo polecenia wskazują bezpośrednio Pythona z `.venv`.

## Testy i kontrola kodu

Uruchomienie testów:

```powershell
.venv\Scripts\python -m pytest
```

Sprawdzenie błędów i formatowania kodu:

```powershell
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
```

## Wykresy danych syntetycznych

Uruchom w głównym katalogu projektu:

```powershell
.venv\Scripts\python -m adaptive_fusion.synthetic_figures
```

Polecenie zapisuje osiem plików PNG w `results/figures/`, po jednym na scenariusz. Każdy wykres pokazuje
średnie cech x1 i x5, udział klasy 1 oraz zmianę relacji między cechami a etykietą. Ustawienia są w sekcji
`[synthetic]` pliku `config/default.toml`, a scenariusze opisuje
[opis metody](docs/METHOD.md#dane-syntetyczne).

## Sprawdzenie modeli bazowych

```powershell
.venv\Scripts\python -m adaptive_fusion.base_model_check
```

Polecenie wybiera ustawienia czterech modeli, uczy je dla dziesięciu ziaren rozwojowych i mierzy ich błąd
w ośmiu scenariuszach. Liczy też najlepsze stałe wagi, czyli dolną granicę błędu dla wag, które się nie
zmieniają. Na komputerze z 12 wątkami trwa około 40 sekund. W `results/base_models/` zapisuje osiem wykresów
i pięć tabel CSV:

| Plik | Zawartość |
|---|---|
| `excess_error.csv` | nadwyżka błędu modeli i równych wag przed zmianą i po niej |
| `best_model.csv` | najlepszy model przed zmianą i po niej |
| `fixed_weights.csv` | najlepsze stałe wagi i ich błąd na tle najlepszego modelu |
| `error_correlations.csv` | korelacje błędów między modelami |
| `chosen_settings.csv` | wyniki wszystkich sprawdzonych ustawień |

## Sprawdzenie prostej fuzji

```powershell
.venv\Scripts\python -m adaptive_fusion.fusion_check
```

Polecenie wybiera ustawienie stałego kroku z 24 możliwych i porównuje go z punktami odniesienia w ośmiu scenariuszach
na dziesięciu ziarnach rozwojowych. Na komputerze z 12 wątkami trwa około 6 minut. W `results/fusion/` zapisuje osiem
wykresów (błąd i wagi w kolejnych paczkach) i pięć tabel CSV:

| Plik | Zawartość |
|---|---|
| `methods.csv` | błąd w paczkach 120-199, błąd w 20 paczkach po zmianie i ruch wag dla każdej metody i scenariusza |
| `comparisons.csv` | stały krok na tle innych metod i liczba ziaren, w których jest lepszy |
| `grid.csv` | błąd wszystkich 24 ustawień, z korektą, bez niej i z wagami, które jej nie widzą |
| `choices.csv` | trzy sposoby wyboru ustawienia |
| `correction_parameters.csv` | zakres parametrów korekty |

Wykres błędu dla `class_share` ma własną skalę, a pozostałe siedem wspólną.

Ustawienia są w sekcji `[fusion]` pliku `config/default.toml`, a wyniki omawia
[opis metody](docs/METHOD.md#stały-krok-i-punkty-odniesienia).

## Porównanie metod

```powershell
.venv\Scripts\python -m adaptive_fusion.comparison_check
```

Polecenie wybiera najlepsze z 24 ustawień każdej metody (DMA ma 23 różne) i porównuje je ze stałym krokiem w ośmiu scenariuszach na
dziesięciu ziarnach rozwojowych. Modele bazowe są uczone raz na ziarno. Na komputerze z 12 wątkami trwa około
11 minut. W `results/comparison/` zapisuje cztery tabele CSV i dwa wykresy:

| Plik | Zawartość |
|---|---|
| `comparison.csv` | tabela główna: średni błąd, błąd w każdym scenariuszu, błąd tuż po zmianie i ruch wag |
| `settings.csv` | wybrane ustawienia i informacja, które leżą na brzegu siatki |
| `differences.csv` | różnice błędu liczone w parach, ziarno po ziarnie: względem stałego kroku i między wersjami QP-Bayes |
| `grids.csv` | wyniki wszystkich sprawdzonych ustawień i liczba dopasowań stackingu, które się nie zbiegły |
| `error_and_movement.png` | średni błąd a ruch wag, jeden punkt na metodę |
| `weights_concept_sudden.png` | wagi w czasie przy nagłej zmianie relacji: stały krok, DMA, QP-Bayes i BOA |

Siatki są w sekcji `[comparison]` pliku `config/default.toml`, a metody i wyniki omawia
[opis metody](docs/METHOD.md#metody-porównawcze).

## Zbiór Elec2

```powershell
.venv\Scripts\python -m adaptive_fusion.elec2_data
.venv\Scripts\python -m adaptive_fusion.elec2_check
```

Pierwsze polecenie raz pobiera dane z OpenML do `data/elec2.csv` i sprawdza, czy plik jest poprawny. Drugie wybiera
ustawienia modeli bazowych i metod fuzji i porównuje je na okresie strojenia, osobno dla cech „relative” i „levels”.
Potrzebuje tabel z `comparison_check`. Na komputerze z 12 wątkami trwa około 3 minut.

W `results/elec2/` zapisuje to, co wspólne: `synthetic_settings.csv` (ustawienia z danych syntetycznych) i `up_share.png`
(udział UP w kolejnych paczkach). W `results/elec2/relative/` i `results/elec2/levels/` zapisuje po trzy wykresy (błędy,
wagi, parametry korekty) i osiem tabel CSV:

| Plik | Zawartość |
|---|---|
| `main.csv` | tabela główna: każda metoda z ustawieniami z Elec2 i z danych syntetycznych oraz różnica względem stałego kroku |
| `all_settings.csv` | wyniki wszystkich ustawień każdej metody |
| `base_models.csv` | modele bazowe bez korekty na tle punktów odniesienia |
| `base_model_settings.csv` | wyniki wszystkich ustawień modeli bazowych na walidacji |
| `change_needed.csv` | czy zmienianie wag było potrzebne, według nowej i starszej [zasady](docs/METHOD.md#kiedy-zmienianie-wag-było-potrzebne), i margines $\delta$ |
| `correction.csv` | równe wagi i stały krok z korektą i bez niej |
| `correction_parameters.csv` | parametry korekty użyte w każdej paczce |
| `autocorrelations.csv` | autokorelacja prognoz modeli |

Osobne polecenie sprawdza, jak wyniki zależą od ziarna modeli bazowych. Powtarza sprawdzenie dla 10 ziaren i trwa około
30 minut:

```powershell
.venv\Scripts\python -m adaptive_fusion.elec2_seed_check
```

Tabele zapisuje w `results/elec2_seeds/`, osobno dla obu wersji cech i dwóch wariantów: `kept_settings` (ustawienia modeli jak
w głównym sprawdzeniu) i `chosen_again` (ustawienia modeli wybrane od nowa dla każdego ziarna):

| Plik | Zawartość |
|---|---|
| `methods.csv` | średni błąd, rozrzut między ziarnami i liczba ziaren lepszych od stałego kroku |
| `seeds.csv` | dla każdego ziarna: czy zmienianie wag było potrzebne, według obu zasad |
| `base_models.csv` | średni błąd i rozrzut modeli bazowych bez korekty |
| `errors.csv` | błąd każdego ustawienia dla każdego ziarna |

Obok nich, w folderze każdej wersji cech, są też tabele dla 10 ziaren razem:

| Plik | Zawartość |
|---|---|
| `verdict.csv` | jeden werdykt z 10 ziaren |
| `batch_errors.csv` | błędy w paczkach, z których powstał |
| `recent_share.csv` | metody z korektą na tle prognozy bez modelu: udziału klasy 1 w ostatnich 12 paczkach |
| `frozen_step.csv` | stały krok na tle takiego samego kroku z wagami zatrzymanymi po rozgrzewce |
| `extra_errors.csv` | błąd obu tych dodatkowych prognoz i najlepszego stałego kroku |

Dane, cechy, podział i wyniki omawia [osobny dokument](docs/ELEC2.md).

## Zbiór NBA

```powershell
.venv\Scripts\python -m adaptive_fusion.nba_data
.venv\Scripts\python -m adaptive_fusion.nba_check
```

Pierwsze polecenie raz pobiera z NBA.com sezony 2013/14-2025/26 do `data/nba/` (28 plików, z przerwami między zapytaniami)
i sprawdza ich poprawność. Statystyki pochodzą z NBA.com i podlegają [warunkom tej strony](docs/NBA.md#co-to-za-dane), dlatego
nie ma ich w repozytorium.

Drugie porównuje metody na okresie strojenia dla 10 ziaren modeli bazowych i opisuje absencje graczy. Potrzebuje tabel
z `comparison_check`. Na komputerze z 12 wątkami trwa około 5 minut. Z opcją `--seeds 1` liczy tylko główne ziarno.
Sezonów testowych nie otwiera.

W `results/nba/` zapisuje cztery wykresy (błędy, wagi, parametry korekty, absencje), te same tabele co dla Elec2 (poza
autokorelacją) oraz:

| Plik | Zawartość |
|---|---|
| `answers.csv` | odpowiedzi na cztery pytania dla każdego ziarna |
| `references.csv` | modele bazowe na tle punktów odniesienia, z przedziałami |
| `block_lengths.csv`, `change_needed_blocks.csv` | przedziały dla innych długości bloków |
| `synthetic_settings.csv`, `synthetic_excess.csv` | ustawienia z danych syntetycznych i ich strata |
| `absences_*.csv` | analizy absencji |
| `seeds/` | tabele dla 10 ziaren, takie jak w `results/elec2_seeds/`, razem z `verdict.csv`, `recent_share.csv` i `frozen_step.csv` |
| `forecasts/` | prognozy modeli bazowych dla każdego ziarna |

Dane, cechy, podział i wyniki omawia [osobny dokument](docs/NBA.md).

## Zbiór Bank Marketing

Pobierz plik `bank-additional-full.csv` ze [strony UCI](https://doi.org/10.24432/C5K306) i zapisz go jako
`data/bank/bank-additional-full.csv`. Potem uruchom:

```powershell
.venv\Scripts\python -m adaptive_fusion.bank_data
.venv\Scripts\python -m adaptive_fusion.bank_check
```

Pierwsze polecenie sprawdza, czy plik jest poprawny. Drugie porównuje metody na okresie strojenia dla obu wersji cech, „client”
i „economy”, i dla 10 ziaren modeli bazowych. Potrzebuje tabel z `comparison_check`. Na komputerze z 12 wątkami trwa około
14 minut. Z opcją `--seeds 1` liczy tylko główne ziarno, w około półtorej minuty. Okresu testowego używa tylko do kontroli danych.

W `results/bank/client/` i `results/bank/economy/` zapisuje cztery wykresy (błędy, wagi, parametry korekty oraz korekta i wagi razem)
i te same tabele co dla NBA, bez absencji. Dodatkowe tabele:

| Plik | Zawartość |
|---|---|
| `correction_and_weights.csv` | błąd równych wag, stałych wag i stałego kroku, z korektą i bez niej |
| `correction_and_weights_gains.csv` | ile daje korekta, a ile stały krok, z korektą i bez niej |
| `correction_orders.csv` | podział zysku na korektę, dobór wag i ich zmienianie, w obu kolejnościach |
| `large_batches.csv` | udział największych paczek i liczba paczek wygranych przez stały krok |
| `batch_means.csv` | tabela główna ze zwykłą średnią po paczkach obok średniej ważonej liczbą rozmów |

Dane, cechy, podział i wyniki omawia [osobny dokument](docs/BANK.md).

## Przykład użycia

Dwa modele, dwie obserwacje i równe wagi. Zapisz kod w pliku, np. `przyklad.py`, w głównym katalogu
projektu i uruchom poleceniem `.venv\Scripts\python przyklad.py`:

```python
from adaptive_fusion.config import load_config
from adaptive_fusion.correction import NoCorrection
from adaptive_fusion.fusion import EqualWeights
from adaptive_fusion.metrics import brier_score
from adaptive_fusion.prequential import run
from adaptive_fusion.stream import Stream

stream = Stream(
    P=[[0.8, 0.4], [0.2, 0.6]],  # wiersz: obserwacja, kolumna: model
    y=[1, 0],  # etykiety
    X=[[0.0], [0.0]],  # cechy
)
result = run(stream, EqualWeights(), NoCorrection(), load_config("config/default.toml"))

print(result.corrected)  # [0.6 0.4]
print(round(brier_score(result.corrected, stream.y), 4))  # 0.16
```

## Struktura

| Ścieżka | Zawartość |
|---|---|
| `src/adaptive_fusion/config.py` | wczytanie i sprawdzenie ustawień |
| `src/adaptive_fusion/stream.py` | dane w kolejności czasowej i podział na paczki |
| `src/adaptive_fusion/history.py` | to, co metoda może zobaczyć; pilnuje nieujawnionych etykiet |
| `src/adaptive_fusion/fusion.py` | łączenie modeli, interfejs metody ważenia, równe wagi |
| `src/adaptive_fusion/correction.py` | interfejs korekty kalibracji, brak korekty, skalowanie Platta |
| `src/adaptive_fusion/simplex.py` | dokładny wybór najlepszych wag, nieujemnych i o sumie 1 |
| `src/adaptive_fusion/constant_step.py` | stały krok |
| `src/adaptive_fusion/stacking.py` | stacking: regresja logistyczna dopasowana raz |
| `src/adaptive_fusion/loss_weighting.py` | ważenie według ostatniej straty |
| `src/adaptive_fusion/dma.py` | DMA, tylko warstwa wag |
| `src/adaptive_fusion/qp_bayes.py` | QP-Bayes dla dwóch klas, w dwóch wersjach |
| `src/adaptive_fusion/boa.py` | BOA z zapominaniem |
| `src/adaptive_fusion/reference_methods.py` | pojedynczy model, stałe zoptymalizowane wagi, udział klasy 1 |
| `src/adaptive_fusion/prequential.py` | pętla czasowa |
| `src/adaptive_fusion/metrics.py` | Brier Score, Log Loss, nadwyżka błędu i zmienność wag |
| `src/adaptive_fusion/synthetic.py` | generator danych syntetycznych |
| `src/adaptive_fusion/synthetic_figures.py` | wykresy scenariuszy syntetycznych |
| `src/adaptive_fusion/split.py` | podział w czasie na uczenie, strojenie i test |
| `src/adaptive_fusion/base_models.py` | wybór ustawień i uczenie modeli bazowych, budowa strumienia |
| `src/adaptive_fusion/base_model_check.py` | sprawdzenie, czy najlepszy model się zmienia i czy mieszanka bywa od niego lepsza |
| `src/adaptive_fusion/base_model_figures.py` | wykresy tego sprawdzenia |
| `src/adaptive_fusion/fusion_check.py` | wybór ustawienia stałego kroku i porównanie z punktami odniesienia |
| `src/adaptive_fusion/fusion_figures.py` | wykresy tego porównania |
| `src/adaptive_fusion/comparison_check.py` | strojenie metod porównawczych i porównanie ze stałym krokiem |
| `src/adaptive_fusion/comparison_figures.py` | wykresy tego porównania |
| `src/adaptive_fusion/setting_choice.py` | wybór ustawienia najdokładniejszego i najspokojniejszego |
| `src/adaptive_fusion/real_check.py` | wspólna część sprawdzeń na danych rzeczywistych: uruchomienie metod, wybór ustawień, przedziały, tabele |
| `src/adaptive_fusion/real_figures.py` | wspólne wykresy tych sprawdzeń |
| `src/adaptive_fusion/elec2_data.py` | Elec2: pobieranie, kontrola danych, kalendarz, wczytywanie |
| `src/adaptive_fusion/elec2_features.py` | Elec2: cechy i prognozy z poprzedniej etykiety |
| `src/adaptive_fusion/elec2_check.py` | Elec2: porównanie metod na okresie strojenia |
| `src/adaptive_fusion/elec2_figures.py` | Elec2: wykres udziału UP |
| `src/adaptive_fusion/elec2_seed_check.py` | Elec2: zależność wyników od ziarna modeli bazowych; wspólny werdykt z 10 ziaren dla wszystkich zbiorów rzeczywistych |
| `src/adaptive_fusion/nba_data.py` | NBA: pobieranie, kontrola danych, paczki, okresy, wczytywanie |
| `src/adaptive_fusion/nba_features.py` | NBA: cechy |
| `src/adaptive_fusion/nba_absences.py` | NBA: indeks absencji i jego analiza |
| `src/adaptive_fusion/nba_check.py` | NBA: porównanie metod na okresie strojenia, dla 10 ziaren |
| `src/adaptive_fusion/nba_figures.py` | NBA: wykres absencji |
| `src/adaptive_fusion/bank_data.py` | Bank Marketing: kontrola danych, odtworzenie dat, paczki, okresy, wczytywanie |
| `src/adaptive_fusion/bank_features.py` | Bank Marketing: cechy |
| `src/adaptive_fusion/bank_check.py` | Bank Marketing: porównanie metod na okresie strojenia, dla 10 ziaren |
| `src/adaptive_fusion/bank_figures.py` | Bank Marketing: wykres korekty i wag |
| `config/default.toml` | domyślne ustawienia eksperymentu |
| `tests/` | testy |
| `docs/METHOD.md` | opis metody, danych syntetycznych, modeli bazowych, prostej fuzji, metod porównawczych i zasad strojenia, wersja robocza |
| `docs/ELEC2.md` | opis zbioru Elec2, cech, podziału i wyników na okresie strojenia |
| `docs/NBA.md` | opis zbioru NBA, cech, podziału, wyników na okresie strojenia i absencji |
| `docs/BANK.md` | opis zbioru Bank Marketing, cech, podziału i wyników na okresie strojenia |
| `docs/ROADMAP.md` | etapy projektu |
| `pyproject.toml` | wersja Pythona, zależności i ustawienia narzędzi |

Zbiory danych (`data/`) i wyniki eksperymentów (`results/`) nie są przechowywane w repozytorium.
