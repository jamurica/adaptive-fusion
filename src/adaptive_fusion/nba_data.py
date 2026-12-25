"""The NBA data set: download, integrity checks, batches, periods and loader.

One row is one regular season game, and the label is 1 if the home team won. The rows are ordered by
date and then by GAME_ID. Every season has two files: rows of teams (T) and rows of players (P).
Teams and players are always matched by TEAM_ID and PLAYER_ID, because names and abbreviations
change.

In some games on a neutral court both rows say that the team is a visitor. The home team of such a
game is taken from the schedule of NBA.com, which is a third file (S) of the season.

Run: python -m adaptive_fusion.nba_data
Every file is downloaded once. Files that already exist are only checked. The test seasons are only
checked: nothing about their results is calculated or printed.
"""

import csv
import hashlib
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import numpy as np

from adaptive_fusion.base_model_check import CONFIG_PATH
from adaptive_fusion.config import NbaSettings, load_config, load_nba_settings
from adaptive_fusion.split import Periods

DATA_DIR = Path("data/nba")
MANIFEST = "downloads.csv"  # when and with what every file was downloaded

TEAMS, PLAYERS = "T", "P"  # values of PlayerOrTeam
SCHEDULE = "S"
# The only columns that are used. The files keep all of them.
USED_COLUMNS = {
    TEAMS: (
        "SEASON_ID",
        "TEAM_ID",
        "GAME_ID",
        "GAME_DATE",
        "MATCHUP",
        "WL",
        "FGA",
        "FTA",
        "OREB",
        "TOV",
        "PTS",
    ),
    PLAYERS: ("SEASON_ID", "PLAYER_ID", "TEAM_ID", "GAME_ID", "MIN", "PTS"),
    SCHEDULE: ("GAME_ID", "HOME_TEAM_ID", "AWAY_TEAM_ID"),  # the file has nothing else
}
SCHEDULE_NAMES = ("gameId", "homeTeam_teamId", "awayTeam_teamId")  # the same columns at the source
NUMBERS = ("FGA", "FTA", "OREB", "TOV", "PTS", "MIN")

N_TEAMS = 30
FULL_SEASON = 1230  # games
FREE_THROW_WEIGHT = 0.44  # part of a possession used by one free throw

REQUEST_PAUSE = 2.5  # seconds between two requests
RETRY_PAUSES = (10, 30, 90)  # seconds before every repeated request
TIMEOUT = 60


class IntegrityError(ValueError):
    """Raised when a file cannot be read as the data set we expect."""


Table = dict[str, np.ndarray]  # the used columns of one file


# --- Reading ---


def file_path(data_dir: Path, season: str, kind: str) -> Path:
    return data_dir / f"{season}_{kind}.csv"


def read_table(path: Path, kind: str) -> Table:
    """Return the used columns of one file. A missing number becomes nan, a missing text ""."""
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        rows = list(reader)
    missing = [name for name in USED_COLUMNS[kind] if name not in header]
    if missing:
        raise IntegrityError(f"{path}: missing columns {', '.join(missing)}")
    if any(len(row) != len(header) for row in rows):
        raise IntegrityError(f"{path}: rows with a wrong number of values")
    table = {}
    for name in USED_COLUMNS[kind]:
        values = [row[header.index(name)] for row in rows]
        if name in NUMBERS:
            table[name] = np.array([float(v) if v else np.nan for v in values], dtype=float)
        else:
            table[name] = np.array(values, dtype=str)
    return table


def is_home(matchup: np.ndarray) -> np.ndarray:
    """In "BOS vs. LAL" the first team plays at home, in "LAL @ BOS" it is the visitor."""
    return np.char.find(matchup, " vs. ") >= 0


def is_away(matchup: np.ndarray) -> np.ndarray:
    return np.char.find(matchup, " @ ") >= 0


def games_without_host(teams: Table) -> set[str]:
    """Return the games in which both rows say "@"."""
    away = defaultdict(list)
    for game, value in zip(teams["GAME_ID"].tolist(), is_away(teams["MATCHUP"]), strict=True):
        away[game].append(value)
    return {game for game, values in away.items() if len(values) == 2 and all(values)}


def read_teams(data_dir: Path, season: str) -> tuple[Table, list[str]]:
    """Return the team rows of a season and the games whose home team comes from the schedule.

    Only games without a home team are changed: " @ " becomes " vs. " in the row of the home team.
    """
    teams = read_table(file_path(data_dir, season, TEAMS), TEAMS)
    hostless = games_without_host(teams)
    if not hostless:
        return teams, []
    schedule = read_table(file_path(data_dir, season, SCHEDULE), SCHEDULE)
    pairs = zip(schedule["GAME_ID"].tolist(), schedule["HOME_TEAM_ID"].tolist(), strict=True)
    hosts = {pair for pair in pairs if pair[0] in hostless}
    matchup = teams["MATCHUP"].tolist()
    found = []
    for row, key in enumerate(
        zip(teams["GAME_ID"].tolist(), teams["TEAM_ID"].tolist(), strict=True)
    ):
        if key in hosts:
            matchup[row] = matchup[row].replace(" @ ", " vs. ")
            found.append(key[0])
    return {**teams, "MATCHUP": np.array(matchup)}, found


def schedule_faults(teams: Table, schedule: Table) -> list["Fault"]:
    """Check that the schedule names the same home team and visitors as the rows of the games."""
    names = ("GAME_ID", "HOME_TEAM_ID", "AWAY_TEAM_ID")
    planned = {
        game: (home, away)
        for game, home, away in zip(*(schedule[name].tolist() for name in names), strict=True)
    }
    sides = defaultdict(dict)
    columns = teams["GAME_ID"].tolist(), teams["TEAM_ID"].tolist(), is_home(teams["MATCHUP"])
    for game, team, at_home in zip(*columns, strict=True):
        sides[game][bool(at_home)] = team
    return [
        Fault(game, "terminarz podaje innego gospodarza albo gościa")
        for game, side in sides.items()
        if planned.get(game) != (side.get(True), side.get(False))
    ]


@dataclass(frozen=True, eq=False)
class Games:
    """Joined games in time order. All arrays have one value per game."""

    game_id: np.ndarray
    season: np.ndarray  # for example "2014-15"
    date: np.ndarray  # datetime64[D]
    batch: np.ndarray  # number of the batch, from 0 in the first season
    home: np.ndarray  # TEAM_ID as a text
    away: np.ndarray
    home_points: np.ndarray
    away_points: np.ndarray
    possessions: np.ndarray  # mean over both teams

    def select(self, rows: slice) -> "Games":
        """Return some of the games. The batches keep their numbers."""
        return Games(*(getattr(self, field.name)[rows] for field in fields(self)))

    @property
    def y(self) -> np.ndarray:
        """1 if the home team won."""
        return (self.home_points > self.away_points).astype(int)

    @property
    def batch_starts(self) -> tuple[int, ...]:
        """First row of every batch."""
        return tuple(np.unique(self.batch, return_index=True)[1].tolist())

    @property
    def batch_seasons(self) -> np.ndarray:
        """Season of every batch."""
        return self.season[list(self.batch_starts)]


@dataclass(frozen=True, eq=False)
class PlayerRows:
    """One row per player and game. A player without a row did not play."""

    game_id: np.ndarray
    team: np.ndarray
    player: np.ndarray
    minutes: np.ndarray


def join_games(tables: dict[str, Table], min_games: int) -> Games:
    """Join the two rows of every game. tables holds the checked team rows of every season."""
    columns = defaultdict(list)
    for season, table in tables.items():
        possessions = table["FGA"] + FREE_THROW_WEIGHT * table["FTA"] - table["OREB"] + table["TOV"]
        # Sorting both halves by GAME_ID puts the two rows of a game at the same position.
        halves = []
        for part in (is_home(table["MATCHUP"]), is_away(table["MATCHUP"])):
            rows = np.flatnonzero(part)
            halves.append(rows[np.argsort(table["GAME_ID"][rows])])
        home, away = halves
        if not np.array_equal(table["GAME_ID"][home], table["GAME_ID"][away]):
            raise IntegrityError(f"season {season}: the rows of the games do not form pairs")
        columns["game_id"].append(table["GAME_ID"][home])
        columns["season"].append(np.full(len(home), season))
        columns["date"].append(table["GAME_DATE"][home].astype("datetime64[D]"))
        columns["home"].append(table["TEAM_ID"][home])
        columns["away"].append(table["TEAM_ID"][away])
        columns["home_points"].append(table["PTS"][home])
        columns["away_points"].append(table["PTS"][away])
        columns["possessions"].append((possessions[home] + possessions[away]) / 2)
    joined = {name: np.concatenate(parts) for name, parts in columns.items()}
    order = np.lexsort((joined["game_id"], joined["date"]))
    joined = {name: values[order] for name, values in joined.items()}
    return Games(batch=assign_batches(joined["season"], joined["date"], min_games), **joined)


# --- Batches and periods ---


def assign_batches(season: np.ndarray, day: np.ndarray, min_games: int) -> np.ndarray:
    """Return the number of the batch of every game. The games must be in time order.

    Whole days are added until there are at least min_games games. A batch never crosses the border
    of a season, and a last batch with fewer games is joined to the one before it.
    """
    batch = np.zeros(len(season), dtype=int)
    first_batch = 0
    for name in dict.fromkeys(season.tolist()):
        rows = np.flatnonzero(season == name)
        number, count = first_batch, 0
        for one_day in np.unique(day[rows]):
            today = rows[day[rows] == one_day]
            batch[today] = number
            count += len(today)
            if count >= min_games:
                number, count = number + 1, 0
        if 0 < count < min_games and number > first_batch:
            batch[rows[batch[rows] == number]] = number - 1
        first_batch = batch[rows].max() + 1
    return batch


def nba_periods(games: Games, settings: NbaSettings, label_delay: int, min_games: int) -> Periods:
    """Return the periods of games that end with the tuning seasons.

    The batches of the first season have no history of their own, so nothing is learned from them:
    they serve only to calculate features.
    """
    if games.season[-1] != settings.tuning_seasons[-1]:
        raise ValueError(
            f"the data must end with season {settings.tuning_seasons[-1]}, got {games.season[-1]}"
        )
    seasons = games.batch_seasons.tolist()
    return Periods(
        n_rows=len(games.y),
        batch_size=min_games,
        validation_batch=seasons.index(settings.training_seasons[-1]),
        tuning_batch=seasons.index(settings.tuning_seasons[0]),
        test_batch=len(seasons),
        first_training_batch=seasons.index(settings.training_seasons[0]),
        label_delay=label_delay,
        batch_starts=games.batch_starts,
    )


# --- Loader ---


def _loaded_seasons(settings: NbaSettings, include_test: bool) -> list[str]:
    return settings.seasons if include_test else settings.open_seasons


def load_games(
    data_dir: Path, settings: NbaSettings, min_games: int, include_test: bool = False
) -> Games:
    """Return the games up to the end of the tuning seasons. Files of the test seasons stay closed.

    include_test=True is meant only for the final experiments, once.
    """
    seasons = _loaded_seasons(settings, include_test)
    tables = {season: read_teams(data_dir, season)[0] for season in seasons}
    return join_games(tables, min_games)


def load_players(data_dir: Path, settings: NbaSettings, include_test: bool = False) -> PlayerRows:
    """Return the player rows, by default without the test seasons. No model may see them."""
    seasons = _loaded_seasons(settings, include_test)
    return to_players([read_table(file_path(data_dir, s, PLAYERS), PLAYERS) for s in seasons])


def to_players(tables: Sequence[Table]) -> PlayerRows:
    names = ("GAME_ID", "TEAM_ID", "PLAYER_ID", "MIN")
    return PlayerRows(*(np.concatenate([table[name] for table in tables]) for name in names))


# --- Integrity checks ---


class Fault(NamedTuple):
    """One violation. kind never says anything about the result of the game, detail may do it."""

    game_id: str  # "" if the fault concerns the whole season
    kind: str
    detail: str = ""


def season_dates(season: str) -> tuple[np.datetime64, np.datetime64]:
    """Return the widest range of dates of a season: from October to the next September.

    In 2019/20 the regular season ended in August and in 2020/21 it began in December.
    """
    first = int(season[:4])
    return np.datetime64(f"{first}-10-01"), np.datetime64(f"{first + 1}-09-30")


def find_faults(season: str, teams: Table, players: Table) -> list[Fault]:
    """Return all violations in one season, not only the first one."""
    faults = _missing_values(teams, "zespołu") + _missing_values(players, "gracza")
    faults += _season_faults(season, teams, players)
    games = defaultdict(list)
    for row, game in enumerate(teams["GAME_ID"].tolist()):
        games[game].append(row)
    for game, rows in games.items():
        faults += _game_faults(season, game, rows, teams)
    faults += _repeated_games(teams)
    faults += _player_faults(teams, players)
    return faults


def _missing_values(table: Table, owner: str) -> list[Fault]:
    faults = []
    for name, values in table.items():
        empty = np.isnan(values) if name in NUMBERS else values == ""
        for row in np.flatnonzero(empty):
            game = str(table["GAME_ID"][row])
            faults.append(Fault(game, f"brak wartości {name} w wierszu {owner}"))
    return faults


def _season_faults(season: str, teams: Table, players: Table) -> list[Fault]:
    faults = []
    count = len(np.unique(teams["TEAM_ID"]))
    if count != N_TEAMS:
        faults.append(Fault("", f"liczba zespołów to {count}, a nie {N_TEAMS}"))
    # 2 in SEASON_ID means the regular season. So does 002 in GAME_ID, followed by the year.
    for table in (teams, players):
        wrong = table["SEASON_ID"] != f"2{season[:4]}"
        wrong |= ~np.char.startswith(table["GAME_ID"], f"002{season[2:4]}")
        for game in np.unique(table["GAME_ID"][wrong]):
            faults.append(Fault(str(game), "mecz spoza sezonu zasadniczego"))
    return faults


def _game_faults(season: str, game: str, rows: list[int], teams: Table) -> list[Fault]:
    faults = []
    first, last = season_dates(season)
    days = {_day(teams["GAME_DATE"][row]) for row in rows}
    if None in days:
        faults.append(Fault(game, "nieczytelna data"))
    elif any(not first <= day <= last for day in days):
        faults.append(Fault(game, "data poza sezonem"))
    if len(days) > 1:
        faults.append(Fault(game, "różne daty w wierszach meczu"))
    if len(rows) != 2:
        # The other checks compare exactly two rows.
        return [*faults, Fault(game, f"liczba wierszy meczu to {len(rows)}, a nie 2")]
    if len({teams["TEAM_ID"][row] for row in rows}) != 2:
        faults.append(Fault(game, "ten sam zespół w obu wierszach"))
    home, away = is_home(teams["MATCHUP"][rows]), is_away(teams["MATCHUP"][rows])
    if home.sum() != 1 or away.sum() != 1 or np.any(home & away):
        faults.append(Fault(game, "nie ma dokładnie jednego gospodarza i jednego gościa"))
    results, points = teams["WL"][rows].tolist(), teams["PTS"][rows]
    if sorted(results) != ["L", "W"]:
        faults.append(Fault(game, "nie ma dokładnie jednego zwycięzcy"))
    elif not points[results.index("W")] > points[results.index("L")]:
        text = f"punkty {points[results.index('W')]:g} i {points[results.index('L')]:g}"
        faults.append(Fault(game, "zwycięzca nie ma więcej punktów", text))
    return faults


def _day(text: str) -> np.datetime64 | None:
    try:
        return np.datetime64(date.fromisoformat(str(text)))
    except ValueError:
        return None


def _repeated_games(teams: Table) -> list[Fault]:
    """Find a game stored again under another number: one team twice on the same day."""
    seen, faults = {}, []
    columns = (teams[name].tolist() for name in ("TEAM_ID", "GAME_DATE", "GAME_ID"))
    for team, day, game in zip(*columns, strict=True):
        other = seen.setdefault((team, day), game)
        if other != game:
            faults.append(Fault(game, "zespół ma drugi mecz tego samego dnia", f"także {other}"))
    return faults


def _player_faults(teams: Table, players: Table) -> list[Fault]:
    faults, points = [], defaultdict(float)
    keys = list(zip(players["GAME_ID"].tolist(), players["TEAM_ID"].tolist(), strict=True))
    for key, value in zip(keys, players["PTS"].tolist(), strict=True):
        points[key] += value
    for (game, _), count in Counter(zip(keys, players["PLAYER_ID"].tolist(), strict=True)).items():
        if count > 1:
            faults.append(Fault(game[0], "gracz ma dwa wiersze w jednym meczu"))
    team_keys = list(zip(teams["GAME_ID"].tolist(), teams["TEAM_ID"].tolist(), strict=True))
    for key, expected in zip(team_keys, teams["PTS"].tolist(), strict=True):
        if key not in points:
            faults.append(Fault(key[0], "brak wierszy graczy zespołu"))
        elif points[key] != expected:
            text = f"zespół {key[1]}: gracze {points[key]:g}, zespół {expected:g}"
            faults.append(Fault(key[0], "punkty graczy nie sumują się do punktów zespołu", text))
    for game, team in points.keys() - set(team_keys):
        faults.append(Fault(game, "wiersze graczy bez wiersza zespołu", f"zespół {team}"))
    return faults


# --- Download ---


def fetch(season: str, kind: str) -> tuple[list[str], list[list]]:
    """Ask NBA.com for all rows of one season. Return the names of the columns and the rows."""
    # Imported here, because the library is large and only the download needs it.
    from nba_api.stats.endpoints import LeagueGameLog, ScheduleLeagueV2

    if kind == SCHEDULE:
        answer = ScheduleLeagueV2(season=season, timeout=TIMEOUT).season_games.get_dict()
        columns = [answer["headers"].index(name) for name in SCHEDULE_NAMES]
        rows = [[row[i] for i in columns] for row in answer["data"]]
        # The schedule also has results, which are not kept, and games of other kinds.
        return list(USED_COLUMNS[SCHEDULE]), [row for row in rows if str(row[0])[:3] == "002"]

    answer = LeagueGameLog(
        season=season,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation=kind,
        timeout=TIMEOUT,
    ).league_game_log.get_dict()
    return answer["headers"], answer["data"]


def fetch_with_retries(
    season: str, kind: str, fetch_rows: Callable = fetch, sleep: Callable = time.sleep
) -> tuple[list[str], list[list]]:
    """Repeat a failed request at most three times, after longer and longer pauses."""
    for pause in (*RETRY_PAUSES, None):
        try:
            header, rows = fetch_rows(season, kind)
            if not rows:
                raise ValueError("the answer has no rows")
            return header, rows
        except (OSError, ValueError, KeyError) as error:
            # A refused or broken answer is an OSError from requests, or an answer without JSON.
            if pause is None:
                raise
            print(f"  {season} {kind}: {type(error).__name__}, ponawiam za {pause} s")
            sleep(pause)
    raise AssertionError("unreachable")


def download(
    data_dir: Path,
    seasons: Sequence[str],
    fetch_rows: Callable = fetch,
    sleep: Callable = time.sleep,
) -> None:
    """Save the missing files, one request after another. Existing files are not touched."""
    _download(
        [(season, kind) for season in seasons for kind in (TEAMS, PLAYERS)],
        data_dir,
        fetch_rows,
        sleep,
    )


def download_schedules(
    data_dir: Path,
    seasons: Sequence[str],
    fetch_rows: Callable = fetch,
    sleep: Callable = time.sleep,
) -> None:
    """Save the schedules of the seasons that have games without a home team."""
    tables = {season: read_table(file_path(data_dir, season, TEAMS), TEAMS) for season in seasons}
    needed = [season for season, table in tables.items() if games_without_host(table)]
    _download([(season, SCHEDULE) for season in needed], data_dir, fetch_rows, sleep)


def _download(files: list[tuple[str, str]], data_dir: Path, fetch_rows, sleep) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    missing = [(s, kind) for s, kind in files if not file_path(data_dir, s, kind).exists()]
    for number, (season, kind) in enumerate(missing):
        if number > 0:
            sleep(REQUEST_PAUSE)
        path = file_path(data_dir, season, kind)
        header, rows = fetch_with_retries(season, kind, fetch_rows, sleep)
        # An interrupted program must not leave a half of a file under the final name.
        partial = path.with_suffix(".partial")
        with open(partial, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerows([header, *(["" if v is None else v for v in row] for row in rows)])
        partial.replace(path)
        _add_to_manifest(data_dir, path)
        print(f"Zapisano {path}")


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _add_to_manifest(data_dir: Path, path: Path) -> None:
    manifest = data_dir / MANIFEST
    is_new = not manifest.exists()
    with open(manifest, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        if is_new:
            writer.writerow(["plik", "data pobrania", "nba_api", "SHA-256"])
        today = date.today().isoformat()
        writer.writerow([path.name, today, version("nba_api"), checksum(path)])


# --- Report ---


def check_seasons(
    data_dir: Path, settings: NbaSettings, seasons: Sequence[str]
) -> tuple[list[str], bool]:
    """Check the seasons and return lines for the reader and whether everything is correct.

    For a test season a fault is described only by the number of the game and its kind.
    """
    lines, correct = [], True
    for season in seasons:
        is_test = season in settings.test_seasons
        try:
            teams, from_schedule = read_teams(data_dir, season)
            players = read_table(file_path(data_dir, season, PLAYERS), PLAYERS)
            faults = find_faults(season, teams, players)
            if from_schedule:
                path = file_path(data_dir, season, SCHEDULE)
                faults += schedule_faults(teams, read_table(path, SCHEDULE))
        except (IntegrityError, OSError) as error:
            lines.append(f"{season}: nie można wczytać pliku: {error}")
            correct = False
            continue
        n_games = len(np.unique(teams["GAME_ID"]))
        text = f"{season}: {n_games} meczów"
        if n_games != FULL_SEASON:
            text += f" (pełny sezon ma {FULL_SEASON})"
        if not is_test:
            zero = int(np.sum(players["MIN"] == 0))
            text += f", wiersze graczy: {len(players['MIN'])}, w tym z zerem minut: {zero}"
        if from_schedule:
            text += f", gospodarz z terminarza: {len(from_schedule)}"
        if is_test:
            text += ", sezon testowy"
        lines.append(text + (": w porządku" if not faults else f": naruszenia: {len(faults)}"))
        for fault in faults:
            correct = False
            detail = f" ({fault.detail})" if fault.detail and not is_test else ""
            lines.append(f"  {fault.game_id or 'cały sezon'}: {fault.kind}{detail}")
    return lines, correct


def main(config_path: Path = CONFIG_PATH, data_dir: Path = DATA_DIR) -> None:
    """Download the missing files, check all seasons and print what was found."""
    settings = load_nba_settings(config_path)
    try:
        download(data_dir, settings.seasons)
        download_schedules(data_dir, settings.seasons)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(
            f"NBA.com nie zwróciło danych: {type(error).__name__}: {error}\n"
            "Pobrane sezony zostają. Uruchom to polecenie później. Nie używaj innego źródła, bo "
            "może się różnić."
        )
    lines, correct = check_seasons(data_dir, settings, settings.seasons)
    print("\n".join(lines))
    if not correct:
        sys.exit("Kontrola danych NIE przeszła.")
    games = load_games(data_dir, settings, load_config(config_path).batch_size)
    sizes = np.diff([*games.batch_starts, len(games.y)])
    print("Kontrola danych: wszystko się zgadza.")
    print(
        f"Paczki do końca sezonu {settings.tuning_seasons[-1]}: {len(sizes)}, "
        f"od {sizes.min()} do {sizes.max()} meczów"
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
