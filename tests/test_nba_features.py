from dataclasses import replace

import numpy as np
import pytest
from helpers import SMALL_GRIDS
from nba_helpers import copy_tables, games_by_hand, make_nba_tables
from test_nba_data import SETTINGS

from adaptive_fusion.base_models import build_stream, choose_settings, fit_models, validation_scores
from adaptive_fusion.nba_data import TEAMS, join_games, nba_periods
from adaptive_fusion.nba_features import build_features, feature_columns

# The small MLP has only 50 iterations to keep the tests fast, so it is expected not to finish.
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

MIN_GAMES = 12
COLUMNS = feature_columns(SETTINGS.features)
SCHEDULE = [i for i, name in enumerate(COLUMNS) if "rest" in name or "yester" in name]
SCHEDULE += [i for i, name in enumerate(COLUMNS) if "games_played" in name]


@pytest.fixture(scope="module")
def tables():
    every = make_nba_tables(SETTINGS.open_seasons)
    return {season: every[season, TEAMS] for season in SETTINGS.open_seasons}


@pytest.fixture(scope="module")
def games(tables):
    return join_games(tables, MIN_GAMES)


def with_other_result(tables, games, row):
    """Reverse the result of one game and change all its statistics."""
    season, game = str(games.season[row]), games.game_id[row]
    changed = copy_tables(tables)
    table = changed[season]
    rows = np.flatnonzero(table["GAME_ID"] == game)
    table["PTS"][rows] = table["PTS"][rows[::-1]] + 7
    table["WL"][rows] = table["WL"][rows[::-1]]
    for name in ("FGA", "FTA", "OREB", "TOV"):
        table[name][rows] += 9
    result = join_games(changed, MIN_GAMES)
    assert result.y[row] != games.y[row]
    return result


def next_game(games, row, team, first=lambda i: True):
    """Return the row and the side of the next game of a team that fulfils a condition."""
    for i in range(row + 1, len(games.y)):
        if games.date[i] > games.date[row] and team in (games.home[i], games.away[i]) and first(i):
            return i, 0 if games.home[i] == team else 1
    raise AssertionError("the team has no such game")


# --- Hand calculation ---

OLD, NEW = "2013-14", "2014-15"
HAND_GAMES = [
    # season, date, home, away, points, points, possessions
    (OLD, "2014-04-01", "A", "B", 100, 90, 100),  # A won
    (OLD, "2014-04-03", "B", "A", 110, 100, 90),  # A lost
    (OLD, "2014-04-05", "C", "A", 95, 105, 95),  # A won
    (OLD, "2014-04-07", "C", "B", 99, 100, 95),
    (NEW, "2014-10-28", "A", "C", 120, 100, 110),  # A won
    (NEW, "2014-10-30", "B", "A", 101, 100, 100),  # A lost
    (NEW, "2014-10-31", "A", "B", 80, 70, 80),  # the predicted game
]


def test_every_feature_by_hand():
    games = games_by_hand(HAND_GAMES)
    X = build_features(games, replace(SETTINGS, form_games=3), 0)
    found = dict(zip(COLUMNS, X[-1], strict=True))
    # The last 3 games of A: 105:95 (last season), 120:100 and 100:101.
    # The last 3 games of B: 110:100 and 100:99 (last season), 101:100.
    expected = {
        "home_season_win_share": 1 / 2,
        "home_form_win_share": 2 / 3,
        "home_form_point_difference": (10 + 20 - 1) / 3,
        "home_form_points_scored": 100 * (105 + 120 + 100) / (95 + 110 + 100),
        "home_form_points_lost": 100 * (95 + 100 + 101) / (95 + 110 + 100),
        "home_previous_win_share": 2 / 3,
        "home_rest_days": 1,
        "home_played_yesterday": 1,
        "home_games_played": 2,
        "away_season_win_share": 1,
        "away_form_win_share": 1,
        "away_form_point_difference": (10 + 1 + 1) / 3,
        "away_form_points_scored": 100 * (110 + 100 + 101) / (90 + 95 + 100),
        "away_form_points_lost": 100 * (100 + 99 + 100) / (90 + 95 + 100),
        "away_previous_win_share": 2 / 3,
        "away_rest_days": 1,
        "away_played_yesterday": 1,
        "away_games_played": 1,
    }
    assert found == pytest.approx(expected)


def test_first_game_of_a_season():
    X = build_features(games_by_hand(HAND_GAMES), SETTINGS, 0)
    found = dict(zip(COLUMNS, X[4], strict=True))
    assert found["home_season_win_share"] == found["home_previous_win_share"] == 2 / 3
    assert found["home_form_win_share"] == 2 / 3  # all 3 games of the last season
    assert (found["home_rest_days"], found["home_played_yesterday"]) == (7, 0)
    assert found["home_games_played"] == 0


def test_rest_days_have_a_limit():
    rows = [*HAND_GAMES[:5], (NEW, "2014-11-10", "A", "C", 90, 80, 90)]
    found = dict(zip(COLUMNS, build_features(games_by_hand(rows), SETTINGS, 0)[-1], strict=True))
    assert (found["home_rest_days"], found["home_played_yesterday"]) == (7, 0)
    assert found["home_games_played"] == 1


# --- All games compared with a simple, slow calculation ---


@pytest.mark.parametrize("label_delay", [0, 1, 2])
def test_features_match_a_direct_calculation(games, label_delay):
    X = build_features(games, SETTINGS, label_delay)
    names = dict(zip(COLUMNS, range(len(COLUMNS)), strict=True))
    seasons = SETTINGS.open_seasons
    first = np.flatnonzero(games.season == seasons[1])[0]
    checked_starts = 0
    for row in [*range(first, first + 60), *range(first + 60, len(games.y), 7)]:
        for side, team in (("home", games.home[row]), ("away", games.away[row])):
            own = [i for i in range(row) if team in (games.home[i], games.away[i])]
            own = [i for i in own if games.date[i] < games.date[row]]
            this = [i for i in own if games.season[i] == games.season[row]]
            assert X[row, names[f"{side}_games_played"]] == len(this)
            checked_starts += len(this) < 10
            known = own
            if label_delay:
                known = [i for i in own if games.batch[i] <= games.batch[row] - 1 - label_delay]
            won = {i: (games.home[i] == team) == bool(games.y[i]) for i in known}
            before = seasons[seasons.index(str(games.season[row])) - 1]
            previous = [won[i] for i in known if games.season[i] == before]
            current = [won[i] for i in known if games.season[i] == games.season[row]]
            scored = [
                (games.home_points, games.away_points)[games.home[i] != team][i] for i in known
            ]
            total = [games.home_points[i] + games.away_points[i] for i in known]
            last = known[-10:]
            expected = {
                "previous_win_share": np.mean(previous),
                "season_win_share": np.mean(current or previous),
                "form_win_share": np.mean([won[i] for i in last]),
                "form_point_difference": np.mean(2 * np.array(scored[-10:]) - total[-10:]),
                "form_points_scored": 100 * sum(scored[-10:]) / games.possessions[last].sum(),
            }
            for name, value in expected.items():
                assert X[row, names[f"{side}_{name}"]] == pytest.approx(value), (row, name)
    assert checked_starts > 100  # many games in which the form reaches into the last season


def test_only_the_first_season_has_missing_features(games):
    for label_delay in (0, 2):
        X = build_features(games, SETTINGS, label_delay)
        missing = np.isnan(X).any(axis=1)
        assert set(games.season[missing].tolist()) == {SETTINGS.history_season}


# --- No leakage ---


def test_a_result_changes_only_features_of_later_days(tables, games):
    before = build_features(games, SETTINGS, 0)
    for row in range(150, len(games.y) - 60, 83):
        after = build_features(with_other_result(tables, games, row), SETTINGS, 0)
        earlier = games.date <= games.date[row]
        np.testing.assert_array_equal(after[earlier], before[earlier])
        for team in (games.home[row], games.away[row]):
            later, side = next_game(games, row, team)
            half = slice(side * 9, (side + 1) * 9)
            assert not np.array_equal(after[later, half], before[later, half])


def test_with_late_labels_a_result_changes_only_features_of_later_batches(tables, games):
    delay = 2
    before = build_features(games, SETTINGS, delay)
    for row in range(150, len(games.y) - 60, 83):
        after = build_features(with_other_result(tables, games, row), SETTINGS, delay)
        hidden = games.batch <= games.batch[row] + delay
        np.testing.assert_array_equal(after[hidden], before[hidden])
        for team in (games.home[row], games.away[row]):
            later, side = next_game(
                games, row, team, lambda i, row=row: games.batch[i] > games.batch[row] + delay
            )
            half = slice(side * 9, (side + 1) * 9)
            assert not np.array_equal(after[later, half], before[later, half])


def test_the_delay_does_not_change_the_schedule(games):
    X, late = (build_features(games, SETTINGS, delay) for delay in (0, 2))
    np.testing.assert_array_equal(X[:, SCHEDULE], late[:, SCHEDULE])
    assert not np.array_equal(X, late, equal_nan=True)


def test_late_training_labels_do_not_change_the_base_models(games):
    delay = 2
    periods = nba_periods(games, SETTINGS, delay, MIN_GAMES)
    X = build_features(games, SETTINGS, delay)
    unseen = np.isin(games.batch, [periods.tuning_batch - 2, periods.tuning_batch - 1])

    def forecasts(y):
        columns = tuple(range(X.shape[1]))
        scores = validation_scores(X, y, columns, periods, SMALL_GRIDS, 0)
        chosen = choose_settings([scores], SMALL_GRIDS)
        models = fit_models(X, y, columns, periods, chosen, 0)
        return scores, build_stream(models, X, y).P

    y = games.y.astype(float)
    scores, P = forecasts(y)
    other_scores, other_P = forecasts(np.where(unseen, 1 - y, y))
    assert scores == other_scores
    np.testing.assert_array_equal(P, other_P)
    # Labels one batch earlier are known, so the same test must see them.
    seen = np.isin(games.batch, [periods.tuning_batch - 3])
    assert not np.array_equal(P, forecasts(np.where(seen, 1 - y, y))[1])


def test_unknown_feature_is_rejected(games):
    with pytest.raises(ValueError, match="unknown features: odds"):
        build_features(games, replace(SETTINGS, features=["odds"]), 0)
