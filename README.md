# adaptive-fusion

Projekt pracy magisterskiej: algorytm, który łączy prawdopodobieństwa zwracane przez kilka
klasyfikatorów binarnych i dostosowuje ich wagi, gdy dane zmieniają się w czasie.

## Status

**Gotowa jest rama do oceny metod, właściwego algorytmu jeszcze nie ma.**

| Element | Stan |
|---|---|
| Pętla czasowa: najpierw predykcja, potem etykiety, na końcu zmiana wag | zaimplementowana i przetestowana |
| Testy, że predykcja nie korzysta z etykiet z przyszłości | zaimplementowane |
| Równe wagi, brak korekty kalibracji (punkty odniesienia) | zaimplementowane |
| Brier Score i miara zmienności wag | zaimplementowane |
| Algorytm adaptacyjny z bramką i korekta kalibracji | tylko [opis](docs/METHOD.md), wersja robocza |
| Dane, modele bazowe, metody porównawcze | brak |
| Wyniki eksperymentów | brak |

Kolejne etapy opisuje [roadmapa](docs/ROADMAP.md).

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
| `src/adaptive_fusion/correction.py` | interfejs korekty kalibracji, brak korekty |
| `src/adaptive_fusion/prequential.py` | pętla czasowa |
| `src/adaptive_fusion/metrics.py` | Brier Score i zmienność wag |
| `config/default.toml` | domyślne ustawienia eksperymentu |
| `tests/` | testy |
| `docs/METHOD.md` | opis metody, wersja robocza |
| `docs/ROADMAP.md` | etapy projektu |
| `pyproject.toml` | wersja Pythona, zależności i ustawienia narzędzi |

Zbiory danych (`data/`) i wyniki eksperymentów (`results/`) nie są przechowywane w repozytorium.
