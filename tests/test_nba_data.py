from pathlib import Path

import numpy as np
import pytest
from nba_helpers import copy_tables, make_nba_tables, write_nba

from adaptive_fusion import nba_data
from adaptive_fusion.config import NbaSettings, load_nba_settings
from adaptive_fusion.nba_data import (
    DATA_DIR,
    PLAYERS,
    SCHEDULE,
    TEAMS,
    assign_batches,
    check_seasons,
    download,
    download_schedules,
    file_path,
    find_faults,
    join_games,
    load_games,
    load_players,
    nba_periods,
    read_teams,
)

ROOT = Path(__file__).parents[1]
SETTINGS = NbaSettings(
    **{
        **vars(load_nba_settings(ROOT / "config" / "default.toml")),
        "training_seasons": ["2014-15", "2015-16", "2016-17"],
        "tuning_seasons": ["2017-18", "2018-19"],
        "test_seasons": ["2019-20", "2020-21"],
    }
)
SEASON = "2014-15"


@pytest.fixture(scope="module")
def tables():
    return make_nba_tables(SETTINGS.seasons)


@pytest.fixture(scope="module")
def folder(tables, tmp_path_factory):
    return write_nba(tables, tmp_path_factory.mktemp("nba"))


@pytest.fixture
def season(tables):
    """A copy of one season that a test may damage."""
    copied = copy_tables(tables)
    return copied[SEASON, TEAMS], copied[SEASON, PLAYERS]


def without(table, rows):
    return {name: np.delete(values, rows) for name, values in table.items()}


def kinds(teams, players):
    return {(fault.game_id, fault.kind) for fault in find_faults(SEASON, teams, players)}


# --- Joining the rows ---


def test_rows_are_joined_by_game_with_the_right_home_team(tables):
    table = tables[SEASON, TEAMS]
    shuffled = np.random.default_rng(0).permutation(len(table["GAME_ID"]))
    games = join_games({SEASON: {name: v[shuffled] for name, v in table.items()}}, 10)
    for i in (0, 57, len(games.y) - 1):
        rows = np.flatnonzero(table["GAME_ID"] == games.game_id[i])
        home = rows[["vs." in table["MATCHUP"][row] for row in rows]][0]
        away = rows[["@" in table["MATCHUP"][row] for row in rows]][0]
        assert (games.home[i], games.away[i]) == (table["TEAM_ID"][home], table["TEAM_ID"][away])
        assert games.home_points[i] == table["PTS"][home]
        assert games.y[i] == (table["WL"][home] == "W")
        parts = [
            table["FGA"][r] + 0.44 * table["FTA"][r] - table["OREB"][r] + table["TOV"][r]
            for r in (home, away)
        ]
        assert games.possessions[i] == pytest.approx(sum(parts) / 2)
    keys = list(zip(games.date.tolist(), games.game_id.tolist(), strict=True))
    assert keys == sorted(keys)


# --- Batches and periods ---


def test_batches_by_hand():
    # Games per day: 3, 1, 5, 2, 2, 1 in the first season and 2, 2 in the second one.
    counts, seasons = [3, 1, 5, 2, 2, 1, 2, 2], ["a"] * 6 + ["b"] * 2
    day = np.repeat(np.arange(8), counts).astype("datetime64[D]")
    batch = assign_batches(np.repeat(seasons, counts), day, 4)
    # 3 + 1 = 4 close a batch, 5 is one batch, 2 + 2 = 4 is one batch, and the last game is joined
    # to it. The next season starts a new batch.
    assert np.bincount(batch).tolist() == [4, 5, 5, 4]
    # A season with too few games is one short batch and is not joined to the season before it.
    batch = assign_batches(np.repeat(seasons, counts), day, 14)
    assert np.bincount(batch).tolist() == [14, 4]


def test_batches_are_whole_days_of_one_season_with_enough_games(folder):
    games = load_games(folder, SETTINGS, 12)
    sizes = np.bincount(games.batch)
    assert sizes.min() >= 12
    assert len(set(sizes.tolist())) > 3  # they really have different sizes
    assert np.all(np.diff(games.batch) >= 0) and np.all(np.diff(games.batch) <= 1)
    for values in (games.date, games.season):
        for value in np.unique(values):
            batches = np.unique(games.batch[values == value])
            assert values is games.season or len(batches) == 1
    for batch in np.unique(games.batch):
        assert len(np.unique(games.season[games.batch == batch])) == 1
    # Without its last day a batch would be too small. Only the last one of a season may be longer.
    for batch in np.unique(games.batch):
        rows = games.batch == batch
        is_last = np.all(games.season[games.batch == min(batch + 1, games.batch[-1])] != "")
        before_last_day = np.sum(rows & (games.date < games.date[rows].max()))
        next_season = batch == games.batch[games.season == games.season[rows][0]].max()
        assert is_last and (before_last_day < 12 or next_season)


def test_periods_follow_the_seasons(folder):
    games = load_games(folder, SETTINGS, 12)
    periods = nba_periods(games, SETTINGS, 0, 12)

    def seasons(rows):
        return list(dict.fromkeys(games.season[rows].tolist()))

    assert seasons(periods.training) == ["2014-15", "2015-16", "2016-17"]
    assert seasons(periods.fitting) == ["2014-15", "2015-16"]
    assert seasons(periods.validation) == ["2016-17"]
    assert seasons(periods.after_training) == ["2017-18", "2018-19"]
    assert periods.test == slice(len(games.y), len(games.y))
    late = nba_periods(games, SETTINGS, 2, 12)
    left_out = np.unique(games.batch[late.training.stop : periods.training.stop])
    assert left_out.tolist() == [periods.tuning_batch - 2, periods.tuning_batch - 1]


def test_periods_reject_the_test_seasons(folder):
    games = load_games(folder, SETTINGS, 12, include_test=True)
    with pytest.raises(ValueError, match="must end with season 2018-19, got 2020-21"):
        nba_periods(games, SETTINGS, 0, 12)


# --- Integrity checks ---


def test_correct_season_has_no_faults(season):
    assert find_faults(SEASON, *season) == []


def test_missing_row_is_caught(season):
    teams, players = season
    game = teams["GAME_ID"][40]
    found = kinds(without(teams, [40]), players)
    assert (game, "liczba wierszy meczu to 1, a nie 2") in found
    assert (game, "wiersze graczy bez wiersza zespołu") in found


def test_two_home_teams_are_caught(season):
    teams, players = season
    teams["MATCHUP"][41] = teams["MATCHUP"][40].replace(" @ ", " vs. ")
    teams["MATCHUP"][40] = teams["MATCHUP"][40].replace(" @ ", " vs. ")
    expected = "nie ma dokładnie jednego gospodarza i jednego gościa"
    assert kinds(teams, players) == {(teams["GAME_ID"][40], expected)}


def test_wrong_winner_is_caught(season):
    teams, players = season
    teams["WL"][[40, 41]] = teams["WL"][[41, 40]]
    game = teams["GAME_ID"][40]
    assert kinds(teams, players) == {(game, "zwycięzca nie ma więcej punktów")}
    teams["WL"][40:42] = "W"
    assert kinds(teams, players) == {(game, "nie ma dokładnie jednego zwycięzcy")}


def test_repeated_game_is_caught(season):
    teams, players = season
    again = {name: np.concatenate([v, v[40:42]]) for name, v in teams.items()}
    assert kinds(again, players) == {(teams["GAME_ID"][40], "liczba wierszy meczu to 4, a nie 2")}
    # The same game under another number.
    again["GAME_ID"][-2:] = "0021499999"
    assert ("0021499999", "zespół ma drugi mecz tego samego dnia") in kinds(again, players)


def test_other_faults_are_caught(season):
    teams, players = season
    game = teams["GAME_ID"].tolist()
    teams["GAME_DATE"][10:12] = "2015-10-20"
    teams["GAME_DATE"][20] = "2014-13-01"
    teams["FGA"][30] = np.nan
    teams["TEAM_ID"][teams["TEAM_ID"] == "1005"] = "1006"
    players["PTS"][0] += 1
    players["MIN"][5] = np.nan
    found = kinds(teams, players)
    for expected in (
        (game[10], "data poza sezonem"),
        (game[20], "nieczytelna data"),
        (game[30], "brak wartości FGA w wierszu zespołu"),
        ("", "liczba zespołów to 29, a nie 30"),
        (players["GAME_ID"][0], "punkty graczy nie sumują się do punktów zespołu"),
        (players["GAME_ID"][5], "brak wartości MIN w wierszu gracza"),
    ):
        assert expected in found


def test_game_without_players_and_double_player_are_caught(season):
    teams, players = season
    game, team = players["GAME_ID"][0], players["TEAM_ID"][0]
    rows = np.flatnonzero((players["GAME_ID"] == game) & (players["TEAM_ID"] == team))
    assert kinds(teams, without(players, rows)) == {(game, "brak wierszy graczy zespołu")}
    players["PLAYER_ID"][1] = players["PLAYER_ID"][0]
    assert (game, "gracz ma dwa wiersze w jednym meczu") in kinds(teams, players)


def test_report_lists_all_faults_but_hides_results_of_the_test_seasons(tables, tmp_path):
    damaged = copy_tables(tables)
    for name in ("2015-16", "2019-20"):
        teams = damaged[name, TEAMS]
        teams["WL"][[4, 5]] = teams["WL"][[5, 4]]
        teams["WL"][[8, 9]] = teams["WL"][[9, 8]]
    lines, correct = check_seasons(write_nba(damaged, tmp_path), SETTINGS, SETTINGS.seasons)
    assert not correct
    text = "\n".join(lines)
    assert text.count("zwycięzca nie ma więcej punktów") == 4
    old = [line for line in lines if line.startswith("  00215")]
    new = [line for line in lines if line.startswith("  00219")]
    assert len(old) == len(new) == 2
    assert all("(punkty" in line for line in old)
    assert not any("punkty" in line and "(" in line for line in new)
    assert "zerem minut" in lines[0]
    assert not any("zerem" in line for line in lines if "sezon testowy" in line)


def test_report_of_correct_seasons(folder):
    lines, correct = check_seasons(folder, SETTINGS, SETTINGS.seasons)
    assert correct and len(lines) == 8
    assert all(line.endswith("w porządku") for line in lines)


# --- Games on a neutral court ---


def neutral(tables, season=SEASON, row=40):
    """Return the tables in which both rows of one game say "@", and its schedule."""
    changed = copy_tables(tables)
    teams = changed[season, TEAMS]
    game, matchup = teams["GAME_ID"][row], teams["MATCHUP"].copy()
    home = np.char.find(matchup, " vs. ") >= 0
    order = np.argsort(teams["GAME_ID"], kind="stable")
    ids = [teams["TEAM_ID"][order][home[order] == side] for side in (True, False)]
    changed[season, SCHEDULE] = {
        "GAME_ID": teams["GAME_ID"][order][::2],
        "HOME_TEAM_ID": ids[0],
        "AWAY_TEAM_ID": ids[1],
    }
    for i in np.flatnonzero(teams["GAME_ID"] == game):
        teams["MATCHUP"][i] = matchup[i].replace(" vs. ", " @ ")
    return changed, game


def test_home_team_of_a_neutral_game_comes_from_the_schedule(tables, folder, tmp_path):
    changed, game = neutral(tables)
    write_nba(changed, tmp_path)
    fixed, from_schedule = read_teams(tmp_path, SEASON)
    assert from_schedule == [game]
    np.testing.assert_array_equal(fixed["MATCHUP"], tables[SEASON, TEAMS]["MATCHUP"])
    lines, correct = check_seasons(tmp_path, SETTINGS, [SEASON])
    assert correct and "gospodarz z terminarza: 1" in lines[0]
    np.testing.assert_array_equal(
        load_games(tmp_path, SETTINGS, 12).home, load_games(folder, SETTINGS, 12).home
    )


def test_a_neutral_game_missing_from_the_schedule_is_still_a_fault(tables, tmp_path):
    changed, game = neutral(tables)
    schedule = changed[SEASON, SCHEDULE]
    changed[SEASON, SCHEDULE] = without(schedule, np.flatnonzero(schedule["GAME_ID"] == game))
    write_nba(changed, tmp_path)
    lines, correct = check_seasons(tmp_path, SETTINGS, [SEASON])
    assert not correct
    assert lines[1] == f"  {game}: nie ma dokładnie jednego gospodarza i jednego gościa"


def test_a_schedule_that_disagrees_with_another_game_is_caught(tables, tmp_path):
    changed, game = neutral(tables)
    schedule = changed[SEASON, SCHEDULE]
    row = np.flatnonzero(schedule["GAME_ID"] != game)[0]
    home, away = schedule["HOME_TEAM_ID"], schedule["AWAY_TEAM_ID"]
    home[row], away[row] = away[row], home[row]
    lines, correct = check_seasons(write_nba(changed, tmp_path), SETTINGS, [SEASON])
    assert not correct
    expected = f"  {schedule['GAME_ID'][row]}: terminarz podaje innego gospodarza albo gościa"
    assert lines[1:] == [expected]


def test_only_seasons_with_such_games_need_a_schedule(tables, tmp_path):
    changed, _ = neutral(tables)
    schedule = changed.pop((SEASON, SCHEDULE))
    write_nba(changed, tmp_path)
    calls = []

    def fetch(season, kind):
        calls.append((season, kind))
        return list(schedule), list(zip(*(v.tolist() for v in schedule.values()), strict=True))

    for _ in range(2):  # the second time everything is there
        download_schedules(tmp_path, SETTINGS.seasons, fetch, lambda pause: None)
    assert calls == [(SEASON, SCHEDULE)]
    assert check_seasons(tmp_path, SETTINGS, [SEASON])[1]


# --- Loader ---


def test_files_of_the_test_seasons_are_not_even_opened(tables, folder, tmp_path):
    only_open = {key: t for key, t in tables.items() if key[0] in SETTINGS.open_seasons}
    write_nba(only_open, tmp_path)
    games, players = load_games(tmp_path, SETTINGS, 12), load_players(tmp_path, SETTINGS)
    assert games.season[-1] == "2018-19"
    assert set(players.game_id.tolist()) == set(games.game_id.tolist())
    everything = load_games(folder, SETTINGS, 12, include_test=True)
    assert everything.season[-1] == "2020-21"
    np.testing.assert_array_equal(everything.game_id[: len(games.y)], games.game_id)
    with pytest.raises(FileNotFoundError):
        load_games(tmp_path, SETTINGS, 12, include_test=True)


# --- Download ---


def test_download_waits_retries_and_skips_saved_files(tmp_path):
    calls, pauses = [], []

    def fetch(season, kind):
        calls.append((season, kind))
        if len(calls) in (2, 3):
            raise OSError("refused")
        return ["GAME_ID", "PTS"], [["1", None]]

    download(tmp_path, ["2013-14", "2014-15"], fetch, pauses.append)
    files = [file_path(tmp_path, s, k) for s in ("2013-14", "2014-15") for k in (TEAMS, PLAYERS)]
    assert all(path.read_text() == "GAME_ID,PTS\n1,\n" for path in files)
    assert len(calls) == 6
    assert pauses == [2.5, 10, 30, 2.5, 2.5]
    manifest = (tmp_path / "downloads.csv").read_text(encoding="utf-8").splitlines()
    assert len(manifest) == 5 and manifest[1].endswith(nba_data.checksum(files[0]))
    download(tmp_path, ["2013-14", "2014-15"], fetch, pauses.append)
    assert len(calls) == 6


def test_download_gives_up_after_three_repeats(tmp_path):
    pauses = []

    def refuse(season, kind):
        raise OSError("refused")

    with pytest.raises(OSError, match="refused"):
        download(tmp_path, ["2013-14"], refuse, pauses.append)
    assert pauses == [10, 30, 90]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not (ROOT / DATA_DIR).exists(), reason="data/nba is not downloaded")
def test_real_files_pass_the_integrity_checks():
    settings = load_nba_settings(ROOT / "config" / "default.toml")
    lines, correct = check_seasons(ROOT / DATA_DIR, settings, settings.open_seasons)
    assert correct, "\n".join(lines)
