# adaptive-fusion

Projekt pracy magisterskiej: algorytm, który łączy prawdopodobieństwa zwracane przez kilka
klasyfikatorów binarnych i dostosowuje ich wagi, gdy dane zmieniają się w czasie.

## Status

**Tylko konfiguracja, nic nie zaimplementowano.** Repozytorium zawiera pusty pakiet Pythona
i jeden test sprawdzający, czy instalacja działa. Nie ma jeszcze algorytmu, danych ani wyników.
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

## Struktura

| Ścieżka | Zawartość |
|---|---|
| `src/adaptive_fusion/` | kod pakietu |
| `tests/` | testy |
| `docs/ROADMAP.md` | etapy projektu |
| `pyproject.toml` | wersja Pythona, zależności i ustawienia narzędzi |

Zbiory danych (`data/`) i wyniki eksperymentów (`results/`) nie są przechowywane w repozytorium.
