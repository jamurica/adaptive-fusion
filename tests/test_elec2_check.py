import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from helpers import SMALL_GRIDS, make_elec2_table, write_elec2
from test_comparison_check import GRIDS
from test_fusion_check import FUSION
from test_leakage import check_no_leakage

from adaptive_fusion import elec2_check
from adaptive_fusion.comparison_check import DMA, QP_BAYES, STACKING, STEP, TUNED, method_keys
from adaptive_fusion.config import Config, Elec2Settings, SplitSettings
from adaptive_fusion.constant_step import ConstantStep
from adaptive_fusion.correction import PlattCorrection
from adaptive_fusion.dma import DynamicModelAveraging
from adaptive_fusion.elec2_check import (
    CALM_METHODS,
    CheckSettings,
    block_bootstrap,
    build_methods,
    run_base_models,
    run_check,
    save_figures,
    save_tables,
    summary,
    used_parameters,
)
from adaptive_fusion.elec2_data import DAY, load_elec2, to_data
from adaptive_fusion.elec2_features import FEATURES
from adaptive_fusion.elec2_figures import block_means
from adaptive_fusion.fusion_check import EQUAL, FIXED, WITH, WITHOUT, Key
from adaptive_fusion.metrics import brier_score, weight_variation
from adaptive_fusion.prequential import run

# The small MLP has only 50 iterations to keep the tests fast, so it is expected not to finish.
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

# Training: batches 0-15, warm-up: 16-23, scored: 24-39, test period: 40-43.
ELEC2 = Elec2Settings(
    tuning_batch=16,
    first_scored_batch=24,
    test_batch=40,
    features=list(FEATURES),
    bootstrap_block=4,
    bootstrap_samples=200,
)
SETTINGS = CheckSettings(
    config=Config(seed=3, batch_size=DAY),
    split=SplitSettings(
        training_share=0.4, tuning_share=0.2, test_share=0.4, validation_share=0.25
    ),
    model_grids=SMALL_GRIDS,
    fusion=FUSION,
    method_grids=GRIDS,
    elec2=ELEC2,
)
TABLE = make_elec2_table(44)
TUNING_ROW = 16 * DAY


def synthetic_names():
    """Pretend that the last setting of every grid was chosen on artificial data."""
    names = {}
    for name in TUNED:
        last = str(method_keys(name, FUSION, GRIDS)[-1].method)
        names[name] = (last, last if name in CALM_METHODS else None)
    return names


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    return write_elec2(TABLE, tmp_path_factory.mktemp("data") / "elec2.csv")


@pytest.fixture(scope="module")
def data(path):
    return load_elec2(path, ELEC2)


@pytest.fixture(scope="module")
def result(data):
    return run_check(data, SETTINGS, synthetic_names())


def read_tables(paths):
    tables = {}
    for table in paths:
        with open(table, encoding="utf-8-sig", newline="") as file:
            tables[table.name] = list(csv.DictReader(file))
    return tables


# --- Leakage ---


def test_the_test_period_changes_nothing(result, tmp_path):
    changed = {name: values.copy() for name, values in TABLE.items()}
    rows = slice(40 * DAY, None)
    changed["nswprice"][rows] = 5.0
    changed["nswdemand"][rows] = 9.0
    changed["class"][rows] = np.where(changed["class"][rows] == "UP", "DOWN", "UP")
    data = load_elec2(write_elec2(changed, tmp_path / "elec2.csv"), ELEC2)
    again = run_check(data, SETTINGS, synthetic_names())

    save_tables(result, [["a"]], tmp_path / "before")
    save_tables(again, [["a"]], tmp_path / "after")
    names = sorted(file.name for file in (tmp_path / "before").iterdir())
    assert len(names) == 8
    for name in names:
        before, after = ((tmp_path / d / name).read_bytes() for d in ("before", "after"))
        assert before == after, name
    assert summary(again) == summary(result)


def test_data_with_the_test_period_are_rejected():
    with pytest.raises(ValueError, match="must end with the tuning period, at row 1920, got 2112"):
        run_check(to_data(TABLE), SETTINGS, synthetic_names())


def test_nothing_learned_by_the_models_depends_on_rows_after_training(data, result):
    price, demand, y = data.price.copy(), data.demand.copy(), data.y.copy()
    price[TUNING_ROW:] = 3 * price[TUNING_ROW:] + 1
    demand[TUNING_ROW:] += 7
    y[TUNING_ROW:] = 1 - y[TUNING_ROW:]
    again = run_base_models(replace(data, price=price, demand=demand, y=y), SETTINGS)

    before = result.base
    assert (again.scores, again.chosen) == (before.scores, before.chosen)
    # The first tuning row sees only training prices, so its forecast shows the models themselves,
    # together with their scaling.
    np.testing.assert_array_equal(again.stream.P[0], before.stream.P[0])
    assert not np.array_equal(again.stream.P[1], before.stream.P[1])
    assert again.previous.up_after_up == before.previous.up_after_up


def test_probabilities_do_not_depend_on_the_current_price(data, result):
    row = TUNING_ROW + 100
    price = data.price.copy()
    price[row:] += 0.5
    again = run_base_models(replace(data, price=price), SETTINGS).stream.P
    np.testing.assert_array_equal(again[:101], result.base.stream.P[:101])
    assert np.any(again[101] != result.base.stream.P[101])


@pytest.mark.parametrize("label_delay", [0, 2])
@pytest.mark.parametrize("method", [ConstantStep(2, 0.2), DynamicModelAveraging(0.9, False)])
def test_fusion_does_not_know_unrevealed_labels(result, method, label_delay):
    config = Config(seed=0, batch_size=DAY, label_delay=label_delay)
    check_no_leakage(run, method, PlattCorrection(3), config, result.base.stream)


def test_methods_fitted_once_learn_before_the_scored_batches(result):
    weights = result.runs[Key(WITH, FIXED)].weights
    assert np.all(weights[:8] == 0.25)
    assert not np.array_equal(weights[8], weights[7])
    assert np.all(weights[8:] == weights[8])
    methods = build_methods(SETTINGS)
    fitted_once = [methods[Key(WITH, FIXED)], *(methods[key] for key in result.keys(STACKING))]
    assert {method.n_tuning_batches for method, _ in fitted_once} == {8}


def test_late_labels_go_through_the_whole_check(data):
    settings = replace(SETTINGS, config=replace(SETTINGS.config, label_delay=2))
    late = run_check(data, settings, synthetic_names())
    parameters = late.runs[late.step].parameters
    np.testing.assert_array_equal(parameters[:3], [[1, 0]] * 3)
    assert not np.array_equal(parameters[3], [1, 0])
    assert np.all(late.runs[late.step].weights[:3] == 0.25)


# --- Small calculations ---


def test_parameters_are_shifted_to_the_batches_that_use_them():
    fitted = [(1.1, 0.1), (1.2, 0.2), (1.3, 0.3)]
    np.testing.assert_array_equal(used_parameters(fitted, 3, 0), [(1, 0), (1.1, 0.1), (1.2, 0.2)])
    np.testing.assert_array_equal(used_parameters(fitted[:1], 3, 2), [(1, 0)] * 3)


def test_bootstrap_interval():
    assert block_bootstrap(np.full(20, 0.3), 5, 100, seed=1) == pytest.approx((0.3, 0.3))
    # One block as long as the data can be drawn in one way only.
    values = np.arange(10.0)
    assert block_bootstrap(values, 10, 50, seed=1) == pytest.approx((4.5, 4.5))
    with pytest.raises(ValueError, match="fewer than one block"):
        block_bootstrap(values, 11, 50, seed=1)


def test_blocks_give_a_wider_interval_for_similar_neighbours():
    values = np.repeat([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], 10)
    low, high = block_bootstrap(values, 10, 5000, seed=1)
    single_low, single_high = block_bootstrap(values, 1, 5000, seed=1)
    # For independent batches the interval is close to 0 +- 1.96 / sqrt(60).
    assert (single_low, single_high) == pytest.approx((-0.253, 0.253), abs=0.03)
    assert high - low > 1.5 * (single_high - single_low)


def test_block_means_leave_out_an_incomplete_block():
    np.testing.assert_array_equal(block_means(np.arange(7.0), 3), [1, 4])


# --- Results and choices ---


def test_every_setting_is_run(result):
    # Four models, equal weights twice, fixed weights, 2 settings of 7 methods and the constant
    # step without the correction.
    assert len(result.runs) == 4 + 2 + 1 + 7 * 2 + 2
    for key, method in result.runs.items():
        assert method.forecast.shape == (24 * DAY,)
        assert (method.parameters is None) == (key.correction == WITHOUT)


def test_errors_and_movement_cover_only_the_scored_batches(result):
    key, stream = Key(WITH, EQUAL), result.base.stream
    rows = slice(8 * DAY, 24 * DAY)
    expected = brier_score(result.runs[key].forecast[rows], stream.y[rows])
    assert result.error(key) == expected
    assert result.batch_errors(key)[8:].mean() == pytest.approx(expected)
    weights = result.runs[result.step].weights
    assert result.movement(result.step) == weight_variation(weights[8:24])


def test_choices_and_delta_follow_the_rule(result):
    errors = [result.error(key) for key in result.keys(STEP)]
    equal = result.error(Key(WITH, EQUAL))
    gain = equal - min(errors)
    assert result.delta == (0.02 * gain if gain > 0 else 0.003 * equal)
    for name in TUNED:
        errors = [result.error(key) for key in result.keys(name)]
        assert errors[result.choices[name].accurate] == min(errors)
        if name in CALM_METHODS:
            movements = [result.movement(key) for key in result.keys(name)]
            calm = result.choices[name].calm
            assert errors[calm] <= min(errors) + result.delta
            allowed = [
                m for m, e in zip(movements, errors, strict=True) if e <= min(errors) + result.delta
            ]
            assert movements[calm] == min(allowed)


def test_delta_without_a_gain_is_a_part_of_the_error_of_equal_weights(result):
    worse = {
        key: replace(run, forecast=1 - result.base.stream.y.astype(float))
        if key in result.keys(STEP)
        else run
        for key, run in result.runs.items()
    }
    changed = replace(result, runs=worse)
    assert changed.gain < 0
    assert changed.delta == pytest.approx(0.003 * result.error(Key(WITH, EQUAL)))


def test_difference_from_the_constant_step(result):
    assert result.difference(result.step) == (0, 0, 0)
    mean, low, high = result.difference(Key(WITH, EQUAL))
    assert mean == pytest.approx(result.error(Key(WITH, EQUAL)) - result.error(result.step))
    assert low <= mean <= high


def test_autocorrelation_matches_a_direct_calculation(result):
    p = result.base.stream.P[:, 0]
    assert result.autocorrelations["LR"] == pytest.approx(
        [np.corrcoef(p[1:], p[:-1])[0, 1], np.corrcoef(p[48:], p[:-48])[0, 1]]
    )


def test_several_processes_give_the_same_result(data, result):
    again = run_check(data, SETTINGS, synthetic_names(), workers=2)
    for key, method in result.runs.items():
        np.testing.assert_array_equal(again.runs[key].forecast, method.forecast)


# --- Output ---


def test_main_table_shows_both_choices_and_both_sources(result, tmp_path):
    tables = read_tables(save_tables(result, [["a"], ["b"]], tmp_path))
    rows = tables["main.csv"]
    step = [row for row in rows if row["metoda"] == STEP]
    assert [(r["ustawienie wybrane jako"], r["wybrane na"]) for r in step] == [
        ("najdokładniejsze", "Elec2"),
        ("najspokojniejsze", "Elec2"),
        ("najdokładniejsze", "dane syntetyczne"),
        ("najspokojniejsze", "dane syntetyczne"),
    ]
    assert "tych samych paczkach 24-39, więc błąd jest lekko zaniżony" in step[0]["uwaga"]
    assert step[2]["uwaga"] == "nie było dobierane na Elec2"
    stacking = [row for row in rows if row["metoda"] == STACKING]
    assert len(stacking) == 2
    assert stacking[0]["kiedy się uczy"] == "raz, na paczkach 16-23"
    assert stacking[0]["ruch wag"] == "nan"
    assert len(rows) == 5 * 4 + 2 * 2 + 6
    assert len(tables["all_settings.csv"]) == 7 * 2
    assert sum(row["najdokładniejsze"] == "tak" for row in tables["all_settings.csv"]) == 7
    assert sum(row["najspokojniejsze"] == "tak" for row in tables["all_settings.csv"]) == 5
    assert len(tables["base_models.csv"]) == 4 + 3
    assert [row["paczka"] for row in tables["correction_parameters.csv"]][::23] == ["16", "39"]


def test_figures_and_summary_are_ready_to_read(data, result, tmp_path):
    paths = save_figures(data, result, tmp_path)
    names = ["up_share.png", "errors.png", "weights.png", "correction_parameters.png"]
    assert [file.name for file in paths] == names
    assert all(file.stat().st_size > 0 for file in paths)
    text = summary(result)
    for name in (*TUNED, EQUAL, FIXED, "zaniżone"):
        assert name in text


def test_main_checks_the_data_first(path, tmp_path):
    with pytest.raises(SystemExit, match="Brakuje pliku"):
        elec2_check.main(data_path=tmp_path / "missing.csv")
    with pytest.raises(SystemExit, match="NIE przeszła: expected 45312 rows, got 2112"):
        elec2_check.main(data_path=path)


def test_default_settings_give_the_agreed_batches():
    config = Path(__file__).parents[1] / "config" / "default.toml"
    settings = elec2_check.load_check_settings(config)
    assert settings.config.batch_size == 48
    assert (settings.n_warmup, settings.scored) == (63, slice(63, 189))
    assert (settings.warmup_text, settings.scored_text) == ("377-439", "440-565")
    # 12 settings of each of the 7 methods, and the constant step without the correction.
    assert len(build_methods(settings)) == 4 + 2 + 1 + 7 * 12 + 12
    assert {DMA, QP_BAYES} < set(CALM_METHODS)
