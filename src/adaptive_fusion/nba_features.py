"""Features of the base models for the NBA data.

A forecast for a game may use only the results of games from earlier days, also when they belong to
the same batch. Games of the same day are never used. If labels are k batches late, only the results
from batches up to b - 1 - k are known for a game in batch b. The schedule is known in advance, so
rest days and the number of games played do not depend on the delay.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

import numpy as np

from adaptive_fusion.config import NbaSettings
from adaptive_fusion.nba_data import Games

SIDES = ("home", "away")  # order of the two halves of the columns


@dataclass(frozen=True, eq=False)
class TeamGames:
    """Games of one team in time order, seen from its side."""

    season: np.ndarray  # position of the season, so the previous one is smaller by 1
    date: np.ndarray
    batch: np.ndarray
    won: np.ndarray  # 1 or 0
    points: np.ndarray
    points_lost: np.ndarray
    possessions: np.ndarray

    def select(self, rows) -> "TeamGames":
        return TeamGames(*(getattr(self, field.name)[rows] for field in fields(self)))


@dataclass(frozen=True, eq=False)
class Past:
    """Everything a feature of one team may see before one game."""

    results: TeamGames  # games with known results, oldest first
    form: TeamGames  # the last of them, also from the previous season
    season: int
    days: np.ndarray  # days of the earlier games of this season, from the schedule
    today: np.datetime64
    max_rest_days: int


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else np.nan


def _previous_win_share(past: Past) -> float:
    return _mean(past.results.won[past.results.season == past.season - 1])


def _season_win_share(past: Past) -> float:
    won = past.results.won[past.results.season == past.season]
    return _mean(won) if len(won) else _previous_win_share(past)


def _per_100_possessions(points: np.ndarray, possessions: np.ndarray) -> float:
    return float(100 * points.sum() / possessions.sum()) if len(points) else np.nan


def _rest_days(past: Past) -> float:
    if not len(past.days):
        return float(past.max_rest_days)
    return float(min((past.today - past.days[-1]).astype(int), past.max_rest_days))


# To change the features, edit this table and the list in the [nba] section of the config.
FEATURES: dict[str, Callable[[Past], float]] = {
    "season_win_share": _season_win_share,
    "form_win_share": lambda past: _mean(past.form.won),
    "form_point_difference": lambda past: _mean(past.form.points - past.form.points_lost),
    "form_points_scored": lambda past: _per_100_possessions(
        past.form.points, past.form.possessions
    ),
    "form_points_lost": lambda past: _per_100_possessions(
        past.form.points_lost, past.form.possessions
    ),
    "previous_win_share": _previous_win_share,
    "rest_days": _rest_days,
    "played_yesterday": lambda past: float(
        len(past.days) > 0 and past.today - past.days[-1] == np.timedelta64(1, "D")
    ),
    "games_played": lambda past: float(len(past.days)),
}


def feature_columns(names: Sequence[str]) -> list[str]:
    """Return the names of all columns of X: first the home team, then the visitors."""
    return [f"{side}_{name}" for side in SIDES for name in names]


def team_games(games: Games) -> dict[str, tuple[np.ndarray, TeamGames]]:
    """Return for every team the rows of its games and these games seen from its side."""
    seasons = {name: i for i, name in enumerate(dict.fromkeys(games.season.tolist()))}
    number = np.array([seasons[name] for name in games.season.tolist()])
    result = {}
    for team in np.unique(np.concatenate([games.home, games.away])).tolist():
        rows = np.flatnonzero((games.home == team) | (games.away == team))
        at_home = games.home[rows] == team
        points = np.where(at_home, games.home_points[rows], games.away_points[rows])
        lost = np.where(at_home, games.away_points[rows], games.home_points[rows])
        result[team] = (
            rows,
            TeamGames(
                season=number[rows],
                date=games.date[rows],
                batch=games.batch[rows],
                won=(points > lost).astype(float),
                points=points,
                points_lost=lost,
                possessions=games.possessions[rows],
            ),
        )
    return result


def build_features(games: Games, settings: NbaSettings, label_delay: int) -> np.ndarray:
    """Return X with one row per game and the columns from feature_columns.

    A value that needs a game from before the first season is nan. This happens only in the first
    season, which is not used for training.
    """
    names = settings.features
    unknown = [name for name in names if name not in FEATURES]
    if unknown:
        raise ValueError(f"unknown features: {', '.join(unknown)}")
    X = np.empty((len(games.y), len(SIDES) * len(names)))
    for team, (rows, own) in team_games(games).items():
        for i, row in enumerate(rows):
            if label_delay == 0:
                known = own.date < own.date[i]
            else:
                known = own.batch <= own.batch[i] - 1 - label_delay
            results = own.select(known)
            past = Past(
                results=results,
                form=results.select(slice(-settings.form_games, None)),
                season=int(own.season[i]),
                days=own.date[(own.season == own.season[i]) & (own.date < own.date[i])],
                today=own.date[i],
                max_rest_days=settings.max_rest_days,
            )
            side = 0 if games.home[row] == team else 1
            columns = slice(side * len(names), (side + 1) * len(names))
            X[row, columns] = [FEATURES[name](past) for name in names]
    return X
