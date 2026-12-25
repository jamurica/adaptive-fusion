import numpy as np
import pytest
from nba_helpers import games_by_hand

from adaptive_fusion.nba_absences import (
    DRIFT,
    GROUPS,
    NOISE,
    UNCLEAR,
    BatchMeans,
    Bootstrap,
    ChanceTest,
    Estimate,
    ModelDifference,
    absence_index,
    chance_test,
    drift_verdict,
    equal_groups,
    model_differences,
    order_changes,
    rank_correlation,
    ranks,
    team_persistence,
)
from adaptive_fusion.nba_data import PlayerRows

SEASON = "2014-15"


def player_rows(games, minutes):
    """minutes holds one dict per game: {(team, player): minutes}."""
    rows = [
        (str(games.game_id[i]), team, player, value)
        for i, one_game in enumerate(minutes)
        for (team, player), value in one_game.items()
    ]
    columns = [np.array(values) for values in zip(*rows, strict=True)]
    return PlayerRows(*columns[:3], columns[3].astype(float))


def test_index_by_hand():
    days = ("2014-11-01", "2014-11-03", "2014-11-05", "2014-11-07", "2014-11-09")
    games = games_by_hand([(SEASON, day, "A", "B", 100, 90, 100) for day in days])
    b = {("B", "q"): 240}
    minutes = [
        {("A", "p"): 100, ("A", "r"): 140, **b},
        {("A", "p"): 40, ("A", "r"): 200, **b},
        {("A", "p"): 100, ("A", "r"): 90, ("A", "new"): 50, **b},  # new joins here
        {("A", "r"): 240, ("A", "new"): 0, **b},  # p is missing, new has 0 minutes but took part
        {("A", "p"): 240, **b},
    ]
    index = absence_index(games, player_rows(games, minutes), window=3, min_games=2)
    # Fewer than 2 earlier games of this season: no index.
    assert np.isnan(index[:2]).all()
    assert index[2, 0] == 0  # the new player has no earlier minutes and nobody is missing
    assert index[3, 0] == pytest.approx((100 + 40 + 100) / 720)
    # The window now holds games 2-4: r played 200 + 90 + 240 and new 50 + 0.
    assert index[4, 0] == pytest.approx((530 + 50) / 720)
    np.testing.assert_array_equal(index[2:, 1], [0, 0, 0])


def test_index_starts_again_in_every_season():
    rows = [("2013-14", "2014-04-0" + str(d), "A", "B", 9, 8, 90) for d in (1, 3)]
    rows += [(SEASON, "2014-11-0" + str(d), "A", "B", 9, 8, 90) for d in (1, 3)]
    games = games_by_hand(rows)
    minutes = [{("A", "p"): 240, ("B", "q"): 240}] * 4
    index = absence_index(games, player_rows(games, minutes), window=3, min_games=1)
    np.testing.assert_array_equal(index[:, 0], [np.nan, 0, np.nan, 0])


def test_ranks_and_rank_correlation():
    np.testing.assert_array_equal(ranks(np.array([5.0, 1, 5, 9])), [2.5, 1, 2.5, 4])
    a = np.array([1.0, 2, 3, np.nan, 4])
    assert rank_correlation(a, np.exp(a)) == pytest.approx(1)
    assert rank_correlation(a, -(a**3)) == pytest.approx(-1)
    # By hand: the ranks 1, 2, 3 and 2, 1, 3 have the correlation 1 - 6 * 2 / (3 * 8) = 0.5.
    assert rank_correlation(np.array([1.0, 2, 3]), np.array([5.0, 4, 6])) == pytest.approx(0.5)


def test_groups_are_equal_and_ordered():
    values = np.array([3.0, np.nan, 1, 2, 9, 8, 7])
    groups = [rows.tolist() for rows in equal_groups(values)]
    assert groups == [[2, 3], [0, 6], [5, 4]]


def batch_means():
    values = np.array([0.1, 0.3, np.nan, 0.2, 0.4, 0.6, 0.6, 0.8])
    return BatchMeans(values, np.array([0, 0, 1, 1, 1, 2, 2, 3]), np.array(["a", "a", "b", "b"]))


def test_batch_and_season_means_by_hand():
    batches = batch_means()
    np.testing.assert_allclose(batches.means, [0.2, 0.3, 0.6, 0.8])
    assert batches.counts.tolist() == [2, 2, 2, 1]
    assert batches.season_means == pytest.approx({"a": 0.25, "b": 2 / 3})
    np.testing.assert_allclose(
        batches.within_season(batches.means), [-0.05, 0.05, 0.6 - 2 / 3, 0.8 - 2 / 3]
    )


def test_neighbours_from_two_seasons_are_not_a_pair():
    seasons = np.array(["a"] * 4 + ["b"] * 4)
    batches = BatchMeans(np.zeros(8), np.arange(8), seasons)
    values = np.array([1.0, 2, 3, 4, -9, -8, -7, -6])
    assert batches.lag_correlation(values) == pytest.approx(1)


def make_batches(drift, seed=0, n_batches=60, size=40):
    """Return batches of two seasons. With drift their level changes slowly."""
    rng = np.random.default_rng(seed)
    level = drift * np.sin(np.arange(n_batches) / 5)
    values = np.repeat(level, size) + rng.normal(size=n_batches * size)
    batch = np.repeat(np.arange(n_batches), size)
    return BatchMeans(values, batch, np.repeat(["a", "b"], n_batches // 2))


def test_chance_test_finds_drift_and_not_noise():
    noise = chance_test(make_batches(0), 300, seed=1)
    assert noise.variance_p > 0.05 and noise.correlation_p > 0.05
    assert noise.variance == pytest.approx(noise.shuffled_variance, rel=0.4)
    drift = chance_test(make_batches(0.6), 300, seed=1)
    assert drift.variance_p < 0.01 and drift.correlation_p < 0.01
    assert drift.correlation > 0.5
    assert chance_test(make_batches(0.6), 300, seed=1) == drift


def test_a_different_level_of_the_seasons_is_not_called_drift():
    batches = make_batches(0)
    values = batches.values + 5 * (batches.batch >= 30)
    test = chance_test(BatchMeans(values, batches.batch, batches.seasons), 300, seed=1)
    assert test.variance_p > 0.05 and test.correlation_p > 0.05


def test_shuffling_keeps_the_number_of_known_games(monkeypatch):
    batches, seen = batch_means(), []
    original = BatchMeans.means_of

    def recorded(self, values):
        seen.append(values.copy())
        return original(self, values)

    monkeypatch.setattr(BatchMeans, "means_of", recorded)
    chance_test(batches, 20, seed=0)
    assert len(seen) > 20
    for values in seen:
        np.testing.assert_array_equal(np.isnan(values), np.isnan(batches.values))
        for rows in (slice(0, 5), slice(5, 8)):
            np.testing.assert_allclose(np.sort(values[rows]), np.sort(batches.values[rows]))


def test_persistence_of_one_team():
    rows = [(SEASON, f"2014-11-{d:02d}", "A", "B", 9, 8, 90) for d in range(1, 29)]
    games = games_by_hand(rows)
    wave = np.tile([0.0, 1.0], 14)
    result = team_persistence(games, np.column_stack([wave, wave]))
    assert result == pytest.approx({1: -1, 5: -1, 10: 1})


# --- Errors ---


def bootstrap(sizes, block=2, samples=300):
    ends = np.cumsum(sizes)
    batches = [slice(int(e - s), int(e)) for s, e in zip(sizes, ends, strict=True)]
    return Bootstrap.create(batches, block, samples, seed=0)


def test_bootstrap_weights_rows_equally():
    sizes = np.array([1, 3, 2, 4, 5, 1])
    values = np.random.default_rng(0).normal(size=sizes.sum())
    drawing = bootstrap(sizes)
    estimate = drawing.of_rows(lambda rows: values[rows].mean())
    assert estimate.value == pytest.approx(values.mean())
    assert estimate.low < estimate.value < estimate.high


def test_model_differences_match_a_direct_calculation():
    rng = np.random.default_rng(1)
    sizes = np.array([10, 14, 12, 11, 13, 9])
    n = sizes.sum()
    P, y = rng.uniform(size=(n, 4)), rng.integers(0, 2, size=n)
    groups = equal_groups(rng.uniform(size=n))
    drawing = bootstrap(sizes)
    found = model_differences(P, y, groups, drawing)
    assert len(found) == 3 * 6
    row = found[7]  # the second group, LR minus XGB
    assert (row.group, row.first, row.second) == (GROUPS[1], "LR", "XGB")
    inside = np.isin(np.arange(n), groups[1])
    values = (P[:, 0] - y) ** 2 - (P[:, 2] - y) ** 2
    direct = drawing.of_rows(lambda rows: values[rows][inside[rows]].mean())
    assert row.difference == pytest.approx(direct)


def test_order_changes_only_if_both_intervals_leave_out_zero():
    def row(group, value, low, high):
        return ModelDifference(GROUPS[group], "LR", "RF", Estimate(value, low, high))

    assert order_changes([row(0, -1, -2, -0.5), row(2, 1, 0.5, 2)]) == ["LR i RF"]
    assert order_changes([row(0, -1, -2, 0.1), row(2, 1, 0.5, 2)]) == []
    assert order_changes([row(0, 1, 0.5, 2), row(2, 1, 0.5, 2)]) == []


@pytest.mark.parametrize(
    ("variance_p", "correlation_p", "changed", "expected"),
    [
        (0.01, 0.01, True, DRIFT),
        (0.01, 0.01, False, UNCLEAR),
        (0.2, 0.01, True, UNCLEAR),
        (0.2, 0.2, True, UNCLEAR),
        (0.05, 0.05, False, NOISE),
    ],
)
def test_verdict_follows_the_rule(variance_p, correlation_p, changed, expected):
    chance = ChanceTest(1, 1, variance_p, 0, 0, correlation_p, 0)
    assert drift_verdict(chance, changed) == expected
