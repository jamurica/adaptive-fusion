"""How many of a team's recent minutes are missing in a game, and what this looks like over time.

The index is known only after the game, because it needs the list of players who took part. It only
describes the results. No model and no fusion method may see it.
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from typing import NamedTuple

import numpy as np

from adaptive_fusion.base_model_check import SHORT_NAMES
from adaptive_fusion.fusion_check import EQUAL, WITH, Key
from adaptive_fusion.nba_data import Games, PlayerRows
from adaptive_fusion.real_check import RealResult, draw_blocks, interval

N_GROUPS = 3
GROUPS = ("mało absencji", "średnio", "dużo absencji")
DIRECTIONS = ("więcej brakuje gościom", "podobnie", "więcej brakuje gospodarzom")
LAGS = (1, 5, 10)  # games of one team
P_LIMIT = 0.05  # used by the rule in drift_verdict

DRIFT = "wyniki zgodne z dryfem"
NOISE = "nie widać dryfu, wygląda to na szum"
UNCLEAR = "nie da się rozstrzygnąć"


# --- The index ---


def absence_index(games: Games, players: PlayerRows, window: int, min_games: int) -> np.ndarray:
    """Return the index of the home team and of the visitors for every game, shape (n, 2).

    m_j is the share of the team's minutes played by player j in its last window games of the same
    season, before the day of the game. The index is the sum of m_j over the players who did not
    take part in the game. With fewer than min_games such games it is nan.
    """
    minutes = defaultdict(dict)  # (game, team) -> minutes of every player who took part
    columns = (players.game_id, players.team, players.player, players.minutes)
    for game, team, player, value in zip(*(c.tolist() for c in columns), strict=True):
        minutes[game, team][player] = value

    result = np.full((len(games.game_id), 2), np.nan)
    earlier = defaultdict(list)  # (season, team) -> its games so far, one team plays once a day
    for row, (game, season) in enumerate(
        zip(games.game_id.tolist(), games.season.tolist(), strict=True)
    ):
        for side, team in enumerate((str(games.home[row]), str(games.away[row]))):
            present = minutes[game, team]
            recent = earlier[season, team][-window:]
            if len(recent) >= min_games:
                total = defaultdict(float)
                for old in recent:
                    for player, value in old.items():
                        total[player] += value
                missing = sum(value for player, value in total.items() if player not in present)
                result[row, side] = missing / sum(total.values())
            earlier[season, team].append(present)
    return result


# --- Small calculations ---


def ranks(values: np.ndarray) -> np.ndarray:
    """Return the ranks from 1. Equal values share the mean of their ranks."""
    _, positions, counts = np.unique(values, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return (last - (counts - 1) / 2)[positions]


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Return the correlation of the pairs without missing values, or nan if there is none."""
    known = np.isfinite(a) & np.isfinite(b)
    a, b = a[known], b[known]
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    known = np.isfinite(a) & np.isfinite(b)
    return correlation(ranks(a[known]), ranks(b[known]))


def mean_of_known(values) -> float:
    known = [value for value in values if np.isfinite(value)]
    return float(np.mean(known)) if known else np.nan


class Estimate(NamedTuple):
    """A number with its approximate 95% interval."""

    value: float
    low: float
    high: float

    @property
    def is_clear(self) -> bool:
        """The interval leaves out zero."""
        return self.low > 0 or self.high < 0


def equal_groups(values: np.ndarray) -> list[np.ndarray]:
    """Divide the positions of the known values into three equal groups, the smallest first."""
    known = np.flatnonzero(np.isfinite(values))
    return np.array_split(known[np.argsort(values[known], kind="stable")], N_GROUPS)


# --- Batches ---


@dataclass(frozen=True, eq=False)
class BatchMeans:
    """Mean index of every batch. Only games with a known index of both teams count."""

    values: np.ndarray  # one index per game, the mean of both teams, nan if unknown
    batch: np.ndarray  # number of the batch of every game
    seasons: np.ndarray  # season of every batch

    @property
    def counts(self) -> np.ndarray:
        """Number of games with a known index in every batch."""
        return np.bincount(self.batch[np.isfinite(self.values)], minlength=len(self.seasons))

    @property
    def means(self) -> np.ndarray:
        return self.means_of(self.values)

    def means_of(self, values: np.ndarray) -> np.ndarray:
        known = np.isfinite(values)
        sums = np.bincount(self.batch[known], values[known], minlength=len(self.seasons))
        counts = np.bincount(self.batch[known], minlength=len(self.seasons))
        return np.divide(sums, counts, out=np.full(len(counts), np.nan), where=counts > 0)

    @property
    def season_means(self) -> dict[str, float]:
        """Mean over the games of every season."""
        season = self.seasons[self.batch]
        names = dict.fromkeys(self.seasons.tolist())
        return {name: float(np.nanmean(self.values[season == name])) for name in names}

    def within_season(self, means: np.ndarray) -> np.ndarray:
        """Subtract the mean of the season from the mean of every batch."""
        levels = self.season_means
        return means - np.array([levels[name] for name in self.seasons.tolist()])

    def lag_correlation(self, means: np.ndarray) -> float:
        """Correlate every batch with the next one, if both belong to the same season."""
        same = self.seasons[1:] == self.seasons[:-1]
        return correlation(means[:-1][same], means[1:][same])


class ChanceTest(NamedTuple):
    """Batch means compared with the same games shuffled between the batches of their season."""

    variance: float  # mean squared distance of a batch from the mean of its season
    shuffled_variance: float  # mean over the shuffles
    variance_p: float  # part of the shuffles with at least the same variance
    correlation: float  # of neighbouring batches, after subtracting the mean of the season
    shuffled_correlation: float
    correlation_p: float
    plain_correlation: float  # the same without subtracting the mean of the season


def chance_test(batches: BatchMeans, shuffles: int, seed: int) -> ChanceTest:
    """Shuffle the known values within every season. Every batch keeps its number of them."""
    rng = np.random.default_rng(seed)
    known = np.isfinite(batches.values)
    season = batches.seasons[batches.batch]
    groups = [np.flatnonzero(known & (season == name)) for name in batches.season_means]

    def measure(values: np.ndarray) -> tuple[float, float]:
        distances = batches.within_season(batches.means_of(values))
        return float(np.nanmean(distances**2)), batches.lag_correlation(distances)

    variance, lag = measure(batches.values)
    results = []
    for _ in range(shuffles):
        values = batches.values.copy()
        for rows in groups:
            values[rows] = values[rng.permutation(rows)]
        results.append(measure(values))
    variances, lags = np.array(results).T
    # The real order is one of the possible ones, so it is counted too and p is never 0.
    return ChanceTest(
        variance,
        float(variances.mean()),
        float((1 + np.sum(variances >= variance)) / (1 + shuffles)),
        lag,
        float(lags.mean()),
        float((1 + np.sum(lags >= lag)) / (1 + shuffles)),
        batches.lag_correlation(batches.means),
    )


def team_persistence(games: Games, index: np.ndarray) -> dict[int, float]:
    """Return the autocorrelation of a team's index at every lag.

    It is calculated for every team in every season, averaged over the seasons of a team and then
    over the teams.
    """
    series = defaultdict(list)
    for row in range(len(games.y)):
        for side, team in enumerate((str(games.home[row]), str(games.away[row]))):
            series[team, str(games.season[row])].append(index[row, side])
    result = {}
    for lag in LAGS:
        by_team = defaultdict(list)
        for (team, _), values in series.items():
            values = np.array(values)
            by_team[team].append(correlation(values[:-lag], values[lag:]))
        result[lag] = mean_of_known([mean_of_known(values) for values in by_team.values()])
    return result


# --- Errors ---


@dataclass(frozen=True, eq=False)
class Bootstrap:
    """Draws blocks of scored batches and recalculates any number on them."""

    batches: list[slice]  # rows of every scored batch
    drawn: np.ndarray  # numbers of the batches in every draw

    @classmethod
    def create(cls, batches: list[slice], block: int, samples: int, seed: int) -> "Bootstrap":
        return cls(batches, draw_blocks(len(batches), block, samples, seed))

    def of_batches(self, statistic: Callable[[np.ndarray], float]) -> Estimate:
        """statistic gets the numbers of the batches."""
        everything = statistic(np.arange(len(self.batches)))
        values = np.array([statistic(draw) for draw in self.drawn])
        return Estimate(everything, *interval(values[np.isfinite(values)]))

    def of_rows(self, statistic: Callable[[np.ndarray], float]) -> Estimate:
        """statistic gets the rows of all drawn batches. A batch drawn twice counts twice."""
        rows = [np.arange(part.start, part.stop) for part in self.batches]
        return self.of_batches(lambda draw: statistic(np.concatenate([rows[b] for b in draw])))


def group_means(
    values: np.ndarray, groups: list[np.ndarray], bootstrap: Bootstrap
) -> list[Estimate]:
    """Return the mean of values, one per row, in every group of rows.

    The groups stay the same in every draw. Only the batches are drawn.
    """
    result = []
    for group in groups:
        inside = np.zeros(len(values))
        inside[group] = 1
        sums = np.array([(values * inside)[rows].sum() for rows in bootstrap.batches])
        counts = np.array([inside[rows].sum() for rows in bootstrap.batches])
        totals = counts[bootstrap.drawn].sum(axis=1)
        # A draw without any game of the group says nothing about it. With many games none is empty.
        draws = sums[bootstrap.drawn].sum(axis=1)[totals > 0] / totals[totals > 0]
        result.append(Estimate(float(sums.sum() / counts.sum()), *interval(draws)))
    return result


class ModelDifference(NamedTuple):
    """Brier Score of the first model minus that of the second one in one group of games."""

    group: str
    first: str
    second: str
    difference: Estimate


def model_differences(
    P: np.ndarray, y: np.ndarray, groups: list[np.ndarray], bootstrap: Bootstrap
) -> list[ModelDifference]:
    """Compare all pairs of base models in every group of games. P has no correction."""
    errors, by_pair = (P - y[:, None]) ** 2, {}
    for first, second in combinations(range(P.shape[1]), 2):
        names = SHORT_NAMES[first], SHORT_NAMES[second]
        by_pair[names] = group_means(errors[:, first] - errors[:, second], groups, bootstrap)
    return [
        ModelDifference(group, *names, estimates[number])
        for number, group in enumerate(GROUPS)
        for names, estimates in by_pair.items()
    ]


def order_changes(differences: list[ModelDifference]) -> list[str]:
    """Return the pairs of models that are clearly in a different order in two groups.

    The difference must have opposite signs, and both intervals must leave out zero.
    """
    signs = defaultdict(set)
    for row in differences:
        if row.difference.is_clear:
            signs[row.first, row.second].add(row.difference.value > 0)
    return [f"{first} i {second}" for (first, second), found in signs.items() if len(found) == 2]


def drift_verdict(chance: ChanceTest, order_changed: bool) -> str:
    """Say what the absences look like within seasons. The rule comes from the author of the thesis.

    Drift that the weights could follow needs all three signs: batches that differ more than by
    chance, neighbouring batches that are similar, and models in a different order. None of them
    means noise. A few dozen batches cannot prove that there is no drift.
    """
    signs = (chance.variance_p < P_LIMIT, chance.correlation_p < P_LIMIT, order_changed)
    if all(signs):
        return DRIFT
    return UNCLEAR if any(signs) else NOISE


# --- Everything together ---


class ErrorGroup(NamedTuple):
    """Errors in one third of the scored games, divided by the larger index of the two teams."""

    group: str
    games: int
    lowest: float  # the range of the index
    highest: float
    step: Estimate  # Brier Score of the constant step
    equal: Estimate  # Brier Score of equal weights
    models: list[float]  # Brier Score of the base models without the correction


class DirectionGroup(NamedTuple):
    """One third of the scored games, divided by the index of the home team minus the other one."""

    group: str
    games: int
    index_difference: float
    surprise: Estimate  # mean of the label minus the forecast of the constant step


@dataclass(frozen=True, eq=False)
class AbsenceReport:
    """Everything that is shown about the absences. The groups have scored games only."""

    first_batch: int  # number of the first batch in batches
    batches: BatchMeans  # training and tuning seasons
    chance: ChanceTest
    persistence: dict[int, float]
    error_groups: list[ErrorGroup]
    with_error: Estimate  # rank correlations over the scored batches
    with_movement: Estimate
    direction: Estimate  # rank correlation over the scored games
    direction_groups: list[DirectionGroup]
    models: list[ModelDifference]

    @property
    def changed_order(self) -> list[str]:
        return order_changes(self.models)

    @property
    def verdict(self) -> str:
        return drift_verdict(self.chance, bool(self.changed_order))


@dataclass(frozen=True, eq=False)
class ScoredGames:
    """The scored games of one result, with their index and the drawn blocks of batches."""

    index: np.ndarray
    y: np.ndarray
    P: np.ndarray
    groups: list[np.ndarray]  # thirds by the larger index of the two teams
    bootstrap: Bootstrap

    @classmethod
    def create(cls, index: np.ndarray, result: RealResult) -> "ScoredGames":
        """index has a row for every game of the full data, which end with the Stream."""
        settings, rows = result.settings, result.rows
        stream = result.base.stream
        own = index[len(index) - len(stream.y) :][rows]
        batches = [
            slice(part.start - rows.start, part.stop - rows.start)
            for part in result.batches[settings.scored]
        ]
        # The same blocks as in all other intervals of the check.
        drawing = Bootstrap.create(
            batches, settings.bootstrap_block, settings.bootstrap_samples, settings.config.seed
        )
        # The maximum is nan if the index of one team is not known.
        return cls(own, stream.y[rows], stream.P[rows], equal_groups(own.max(axis=1)), drawing)

    def model_differences(self) -> list[ModelDifference]:
        return model_differences(self.P, self.y, self.groups, self.bootstrap)


def describe_absences(
    games: Games, index: np.ndarray, result: RealResult, first_batch: int, shuffles: int
) -> AbsenceReport:
    """Run all analyses. index has two columns and one row per game.

    Batches from first_batch on are described, so the season used only as history is left out.
    """
    settings = result.settings
    described = slice(games.batch_starts[first_batch], None)
    batches = BatchMeans(
        index[described].mean(axis=1),
        games.batch[described] - first_batch,
        games.batch_seasons[first_batch:],
    )
    scored = ScoredGames.create(index, result)
    drawing, y = scored.bootstrap, scored.y
    step, equal = (
        result.runs[key].forecast[result.rows] for key in (result.step, Key(WITH, EQUAL))
    )
    largest = scored.index.max(axis=1)
    errors = [group_means((p - y) ** 2, scored.groups, drawing) for p in (step, equal)]
    error_groups = [
        ErrorGroup(
            GROUPS[i],
            len(rows),
            float(largest[rows].min()),
            float(largest[rows].max()),
            errors[0][i],
            errors[1][i],
            ((scored.P[rows] - y[rows, None]) ** 2).mean(axis=0).tolist(),
        )
        for i, rows in enumerate(scored.groups)
    ]
    in_scored = slice(settings.first_scored_batch - first_batch, settings.test_batch - first_batch)
    means = batches.means[in_scored]
    batch_errors = result.batch_errors(Key(WITH, EQUAL))[settings.scored]
    movement = next_movement(result.runs[result.step].weights, settings.config.label_delay)
    movement = movement[settings.scored]
    # Positive: the home team misses more minutes than the visitors.
    difference = scored.index[:, 0] - scored.index[:, 1]
    surprise = y - step
    thirds = equal_groups(difference)
    return AbsenceReport(
        first_batch,
        batches,
        chance_test(batches, shuffles, settings.config.seed),
        team_persistence(games.select(described), index[described]),
        error_groups,
        drawing.of_batches(lambda drawn: rank_correlation(means[drawn], batch_errors[drawn])),
        drawing.of_batches(lambda drawn: rank_correlation(means[drawn], movement[drawn])),
        drawing.of_rows(lambda rows: rank_correlation(difference[rows], surprise[rows])),
        [
            DirectionGroup(DIRECTIONS[i], len(rows), float(difference[rows].mean()), estimate)
            for i, (rows, estimate) in enumerate(
                zip(thirds, group_means(surprise, thirds, drawing), strict=True)
            )
        ],
        scored.model_differences(),
    )


def next_movement(weights: np.ndarray, label_delay: int) -> np.ndarray:
    """Return how far the weights move when the labels of every batch become known.

    The labels of batch b change the weights between the batches b + delay and b + delay + 1. For
    the last batches there is no next one, so the value is nan.
    """
    steps = np.linalg.norm(np.diff(weights, axis=0), axis=1)[label_delay:]
    return np.concatenate([steps, np.full(len(weights) - len(steps), np.nan)])
