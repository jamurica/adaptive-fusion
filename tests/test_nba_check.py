import csv
from dataclasses import replace

import numpy as np
import pytest
from helpers import SMALL_GRIDS
from nba_helpers import copy_tables, make_nba_tables, write_nba
from test_comparison_check import GRIDS
from test_elec2_check import synthetic_names
from test_fusion_check import FUSION
from test_leakage import check_no_leakage, run_past_class_share
from test_nba_data import SETTINGS as SEASONS

from adaptive_fusion import nba_check
from adaptive_fusion.base_model_check import SHORT_NAMES
from adaptive_fusion.comparison_check import STEP, TUNED
from adaptive_fusion.config import Config
from adaptive_fusion.constant_step import ConstantStep
from adaptive_fusion.correction import PlattCorrection
from adaptive_fusion.dma import DynamicModelAveraging
from adaptive_fusion.elec2_seed_check import CHOSEN_AGAIN, KEPT
from adaptive_fusion.fusion import EqualWeights
from adaptive_fusion.fusion_check import EQUAL, FIXED, WITH, Key
from adaptive_fusion.metrics import brier_score
from adaptive_fusion.nba_absences import (
    ScoredGames,
    absence_index,
    describe_absences,
    next_movement,
)
from adaptive_fusion.nba_check import (
    NbaCheckSettings,
    NbaResult,
    data_settings,
    prepare,
    run_base_models,
    run_seeds,
)
from adaptive_fusion.nba_data import PLAYERS, TEAMS, load_games, load_players
from adaptive_fusion.prequential import run

# The small MLP has only 50 iterations to keep the tests fast, so it is expected not to finish.
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

NBA = replace(SEASONS, bootstrap_block=3, bootstrap_other_blocks=[2], bootstrap_samples=200)
NBA = replace(NBA, absence_shuffles=40, model_seeds=2)
CONFIG = Config(seed=3, batch_size=12)


def make_settings(games, config=CONFIG):
    return NbaCheckSettings(
        config=config,
        model_grids=SMALL_GRIDS,
        fusion=FUSION,
        method_grids=GRIDS,
        **data_settings(games, NBA, config),
    )


@pytest.fixture(scope="module")
def tables():
    return make_nba_tables(NBA.seasons)


@pytest.fixture(scope="module")
def folder(tables, tmp_path_factory):
    return write_nba(tables, tmp_path_factory.mktemp("nba"))


@pytest.fixture(scope="module")
def games(folder):
    return load_games(folder, NBA, CONFIG.batch_size)


@pytest.fixture(scope="module")
def settings(games):
    return make_settings(games)


@pytest.fixture(scope="module")
def data(games, settings):
    return prepare(games, settings)


@pytest.fixture(scope="module")
def checks(data, settings):
    return run_seeds(data, settings, synthetic_names(), 2)


@pytest.fixture(scope="module")
def result(checks) -> NbaResult:
    return checks[CHOSEN_AGAIN].main


@pytest.fixture(scope="module")
def index(folder, games):
    players = load_players(folder, NBA)
    return absence_index(games, players, NBA.absence_games, NBA.absence_min_games)


# --- Periods ---


def test_first_third_of_the_tuning_batches_is_the_warmup(settings, games):
    n_tuning = settings.test_batch - settings.tuning_batch
    assert settings.n_warmup == n_tuning // 3
    assert settings.test_batch == games.batch[-1] + 1
    seasons = games.batch_seasons
    assert seasons[settings.tuning_batch] == "2017-18" != seasons[settings.tuning_batch - 1]
    assert settings.borders[settings.tuning_batch] == "2017/18"
    sizes = np.bincount(games.batch)[settings.tuning_batch :]
    assert settings.periods.stream_batch_sizes == tuple(sizes)


# --- Reference points ---


def test_reference_points_by_a_direct_calculation(result, data, games, settings):
    start = settings.periods.after_training.start
    scored = np.flatnonzero(games.batch >= settings.first_scored_batch)
    y = games.y[scored]
    rows = {row[0]: row[1:] for row in result.reference_rows()}
    assert rows[nba_check.HOME] == ["", "", pytest.approx(y.mean())]
    in_training = np.isin(games.season, NBA.training_seasons)
    share = games.y[in_training].mean()
    assert result.base.home_share == share
    assert rows[nba_check.HOME_SHARE][0] == pytest.approx(np.mean((share - y) ** 2))

    def wins(team, i):
        for season in (games.season[i], f"{int(games.season[i][:4]) - 1}-{games.season[i][2:4]}"):
            own = (games.season == season) & (games.date < games.date[i])
            home, away = own & (games.home == team), own & (games.away == team)
            if (home | away).any():
                return (games.y[home].sum() + (1 - games.y[away]).sum()) / (home | away).sum()
        raise AssertionError

    picks = [wins(games.home[i], i) >= wins(games.away[i], i) for i in scored]
    np.testing.assert_array_equal(data.better_record[scored], np.array(picks, dtype=float))
    np.testing.assert_array_equal(result.base.better_record, data.better_record[start:])
    assert rows[nba_check.BETTER_RECORD][2] == pytest.approx(np.mean(picks == y))


def test_models_are_compared_with_the_references_game_by_game(result):
    y, rows = result.base.stream.y, result.rows
    found = {row[:3]: row[3] for row in result.against_references}
    assert len(found) == 4 * 4
    p = result.base.stream.P[:, 2]
    share = np.full(len(y), result.base.home_share)
    expected = brier_score(p[rows], y[rows]) - brier_score(share[rows], y[rows])
    estimate = found["XGB", nba_check.HOME_SHARE, "Brier Score"]
    assert estimate.value == pytest.approx(expected)
    assert estimate.low <= estimate.value <= estimate.high
    hits = found["XGB", nba_check.HOME, "trafność"].value
    assert hits == pytest.approx(np.mean((p[rows] > 0.5) == y[rows]) - y[rows].mean())


# --- Different sizes of batches ---


def test_errors_and_differences_count_every_game_once(result):
    assert len(set(result.sizes.tolist())) > 2
    fixed = Key(WITH, FIXED)
    y, rows = result.base.stream.y[result.rows], result.rows
    errors = [np.mean((result.runs[k].forecast[rows] - y) ** 2) for k in (result.step, fixed)]
    assert result.error(result.step) == pytest.approx(errors[0])
    assert result.gain_from_change[0] == pytest.approx(errors[0] - errors[1])


@pytest.mark.parametrize("label_delay", [0, 2])
@pytest.mark.parametrize("method", [ConstantStep(1, 0.5), DynamicModelAveraging(0.9, True)])
def test_fusion_does_not_know_unrevealed_labels(result, method, label_delay):
    config = Config(seed=0, batch_size=12, label_delay=label_delay)
    check_no_leakage(run, method, PlattCorrection(3), config, result.base.stream)


def test_past_share_does_not_know_unrevealed_labels(result):
    # Reversing a batch with the same number of zeros and ones does not change the share, so the
    # check would see no reaction. One label of such a batch is changed first.
    y = result.base.stream.y.copy()
    for rows in result.batches:
        if 2 * y[rows].sum() == len(y[rows]):
            y[rows.start] = 1 - y[rows.start]
    stream = replace(result.base.stream, y=y)
    check_no_leakage(run_past_class_share, EqualWeights(), PlattCorrection(3), CONFIG, stream)


def test_late_labels_go_through_the_whole_check(games):
    late = make_settings(games, replace(CONFIG, label_delay=2))
    base = run_base_models(prepare(games, late), late)
    in_training = np.flatnonzero(np.isin(games.season, NBA.training_seasons))
    known = in_training[games.batch[in_training] < late.tuning_batch - 2]
    assert base.home_share == games.y[known].mean()
    assert len(base.stream.y) == np.sum(games.batch >= late.tuning_batch)


# --- Seeds ---


def test_seeds_change_the_forecasts_and_not_the_settings(checks):
    check = checks[CHOSEN_AGAIN]
    assert check.seeds == checks[KEPT].seeds == (3, 4)
    first, second = (result.base.stream.P for result in check.results)
    assert not np.array_equal(first[:, 1], second[:, 1])
    np.testing.assert_allclose(first[:, 0], second[:, 0])
    assert all(result.settings.config.seed == 3 for result in check.results)


def test_means_over_the_seeds_are_means_of_errors_and_movements(checks):
    check = checks[CHOSEN_AGAIN]
    rows = nba_check.mean_rows(check)
    assert len(rows) == len(check.main.main_rows)
    first, second = check.results
    step = first.step
    row = next(r for r in rows if r[3] == str(step.method))
    assert row[4:6] == pytest.approx(
        [first.error(step), (first.error(step) + second.error(step)) / 2]
    )
    assert row[8] == pytest.approx((first.movement(step) + second.movement(step)) / 2)


def test_excess_of_synthetic_settings(result):
    excess = result.synthetic_excess(0.001)
    assert {name for name, _ in excess} == set(TUNED)
    last = result.keys(STEP)[-1]
    expected = (result.error(last) - result.error(result.step)) / 0.001
    assert excess[STEP, nba_check.ACCURATE] == pytest.approx(expected)
    assert min(value for (_, label), value in excess.items() if label == nba_check.ACCURATE) >= 0


# --- Absences ---


def test_absence_report_matches_a_direct_calculation(games, index, result, settings):
    first = settings.periods.first_training_batch
    report = describe_absences(games, index, result, first, 20)
    batches = report.batches
    assert batches.seasons[0] == NBA.training_seasons[0]
    in_batch = index[games.batch == settings.first_scored_batch].mean(axis=1)
    found = batches.means[settings.first_scored_batch - first]
    assert found == pytest.approx(np.nanmean(in_batch))

    scored = np.flatnonzero(games.batch >= settings.first_scored_batch)
    largest = index[scored].max(axis=1)
    known = scored[np.isfinite(largest)]
    assert sum(row.games for row in report.error_groups) == len(known)
    highest = known[np.argsort(largest[np.isfinite(largest)], kind="stable")][-len(known) // 3 :]
    row = report.error_groups[-1]
    highest = highest[-row.games :]
    p = result.runs[Key(WITH, EQUAL)].forecast[highest - settings.periods.after_training.start]
    assert row.equal.value == pytest.approx(np.mean((p - games.y[highest]) ** 2))
    for group in report.direction_groups:
        assert group.surprise.low <= group.surprise.value <= group.surprise.high
    differences = [group.index_difference for group in report.direction_groups]
    assert differences == sorted(differences)


def test_scored_games_have_their_own_index(games, index, result, settings):
    scored = ScoredGames.create(index, result)
    rows = games.batch >= settings.first_scored_batch
    np.testing.assert_array_equal(scored.index, index[rows])
    np.testing.assert_array_equal(scored.y, games.y[rows])
    parts = scored.bootstrap.batches
    assert [part.stop - part.start for part in parts] == np.bincount(games.batch[rows])[
        settings.first_scored_batch :
    ].tolist()


def test_next_movement_is_the_first_one_that_knows_the_batch():
    weights = np.array([[1.0, 0], [0.4, 0.6], [0.4, 0.6], [0, 1]])
    root = np.sqrt(2)
    np.testing.assert_allclose(next_movement(weights, 0), [0.6 * root, 0, 0.4 * root, np.nan])
    np.testing.assert_allclose(next_movement(weights, 1), [0, 0.4 * root, np.nan, np.nan])


# --- The whole command ---


@pytest.fixture(scope="module")
def run_main(tmp_path_factory):
    """Return a function that runs the command on a folder and gives all its tables."""

    def run_on(tables, n_seeds=1):
        folder = write_nba(tables, tmp_path_factory.mktemp("data"))
        output = tmp_path_factory.mktemp("output")
        header = [["metoda"], ["stały krok"]]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(nba_check, "load_nba_settings", lambda path: NBA)
            patch.setattr(nba_check, "load_config", lambda path: CONFIG)
            patch.setattr(nba_check, "load_check_settings", lambda path, g: make_settings(g))
            patch.setattr(nba_check, "load_synthetic", lambda path: (synthetic_names(), header))
            nba_check.main(None, folder, None, output, n_seeds, workers=2)
        texts = {str(p.relative_to(output)): p.read_bytes() for p in output.rglob("*.csv")}
        assert len(list(output.glob("*.png"))) == 4
        return texts

    return run_on


@pytest.fixture(scope="module")
def outputs(run_main, tables):
    return run_main(tables)


def test_test_seasons_change_nothing_in_the_check(run_main, tables, outputs):
    changed = copy_tables(tables)
    for season in NBA.test_seasons:
        table = changed[season, TEAMS]
        table["PTS"] = table["PTS"][::-1].copy()  # the integrity checks would reject this
        changed[season, PLAYERS]["MIN"] += 5
    assert run_main(changed) == outputs


def test_player_rows_change_only_the_description_of_absences(run_main, tables, outputs):
    changed = copy_tables(tables)
    for season in NBA.open_seasons:
        table = changed[season, PLAYERS]
        table["MIN"] = np.random.default_rng(0).permutation(table["MIN"])
    after = run_main(changed)
    different = {name for name in outputs if after[name] != outputs[name]}
    assert after.keys() == outputs.keys()
    assert {"absences_batches.csv", "absences_errors.csv"} <= different
    assert all(name.startswith("absences_") or name == "answers.csv" for name in different)


def test_tables_of_several_seeds(run_main, tables, outputs):
    files = {name.replace("\\", "/"): text for name, text in run_main(tables, 2).items()}
    for variant in (KEPT, CHOSEN_AGAIN):
        assert f"seeds/{variant}/methods.csv" in files
    assert "seeds/means.csv" in files
    answers = list(csv.reader(files["answers.csv"].decode("utf-8-sig").splitlines()))
    assert [row[0] for row in answers[1:]] == ["3", "4"]
    forecasts = list(csv.reader(files["forecasts/seed_4.csv"].decode().splitlines()))
    assert forecasts[0] == ["GAME_ID", "paczka", *SHORT_NAMES]
    # More seeds do not change the main tables.
    for name in ("main.csv", "change_needed.csv", "absences_errors.csv"):
        assert files[name] == outputs[name]


def test_the_check_stops_if_the_data_have_a_fault(run_main, tables):
    changed = copy_tables(tables)
    changed["2014-15", TEAMS]["WL"][0] = "W"
    changed["2014-15", TEAMS]["WL"][1] = "W"
    with pytest.raises(SystemExit, match="nie ma dokładnie jednego zwycięzcy"):
        run_main(changed)
