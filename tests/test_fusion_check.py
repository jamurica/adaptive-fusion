import csv
from dataclasses import replace

import numpy as np
import pytest
from helpers import SMALL_DATA, SMALL_GRIDS, SMALL_SPLIT

from adaptive_fusion import base_model_check, fusion_check
from adaptive_fusion.base_model_check import Settings
from adaptive_fusion.config import Config, FusionSettings, SeedSets
from adaptive_fusion.fusion_check import (
    EQUAL,
    FIXED,
    SHARE,
    UNSEEN,
    WITH,
    WITHOUT,
    FusionResult,
    Key,
    MethodRun,
    StepSetting,
    choose_setting,
    grid_edges,
    run_check,
    save_figures,
    save_tables,
    summary,
)
from adaptive_fusion.synthetic import SCENARIOS, generate

SETTINGS = Settings(
    config=Config(seed=0, batch_size=10),
    synthetic=SMALL_DATA,
    split=SMALL_SPLIT,
    seeds=SeedSets(development_first=1, development_last=2, test_first=3, test_last=4),
    grids=SMALL_GRIDS,
)
# The small data have 40 batches: 0-15 training, 16-23 tuning, 24-39 test, change in batch 30.
FUSION = FusionSettings(
    correction_window=3,
    first_scored_batch=24,
    last_scored_batch=39,
    batches_after_change=5,
    constant_step_windows=[1, 2],
    constant_step_sizes=[0.5],
)


@pytest.fixture(scope="module")
def checked():
    """Run the whole check on small data and record the seeds it generates."""
    used_seeds = set()

    def recorded_generate(scenario, settings, seed):
        used_seeds.add(seed)
        return generate(scenario, settings, seed)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base_model_check, "generate", recorded_generate)
        patch.setattr(fusion_check, "generate", recorded_generate)
        # The small MLP has only 50 iterations, so its warnings are expected.
        with pytest.warns(match="Maximum iterations"):
            result = run_check(SETTINGS, FUSION)
    return result, used_seeds


def read_table(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


# --- The choice of the setting, on numbers written by hand ---


def test_choice_depends_on_the_scale_of_the_scenarios():
    grid = [StepSetting(2, 0.1), StepSetting(4, 0.1)]
    # The second scenario has large errors, so it decides about the plain mean.
    errors = np.array([[1.0, 50.0], [3.0, 40.0]])
    choice = choose_setting(errors, grid)
    assert (choice.setting, choice.criterion) == (grid[1], 21.5)
    # Divided by the errors of equal weights: (0.5 + 1) / 2 = 0.75 and (1.5 + 0.8) / 2 = 1.15.
    choice = choose_setting(errors, grid, divisor=np.array([2.0, 50.0]))
    assert choice.setting == grid[0]
    assert choice.criterion == pytest.approx(0.75)
    # The first of equally good settings wins.
    assert choose_setting(np.ones((2, 2)), grid).setting == grid[0]


def test_edges_of_the_grid_are_reported():
    fusion = replace(FUSION, constant_step_windows=[2, 4, 8], constant_step_sizes=[0.1, 0.5])
    assert grid_edges(StepSetting(4, 0.1), fusion) == ["krok"]
    assert grid_edges(StepSetting(8, 0.5), fusion) == ["okno", "krok"]
    one_window = replace(FUSION, constant_step_windows=[2], constant_step_sizes=[0.1, 0.2, 0.5])
    assert grid_edges(StepSetting(2, 0.2), one_window) == []


def test_delta_and_choices_match_hand_calculation():
    fusion = replace(FUSION, constant_step_windows=[1], constant_step_sizes=[0.1, 0.5])
    small, large = Key(WITH, StepSetting(1, 0.1)), Key(WITH, StepSetting(1, 0.5))

    def runs(scenario):
        # The larger step is much better in class_share and slightly worse everywhere else.
        errors = (100, 90, 10) if scenario == "class_share" else (10, 4, 5)
        keys = (Key(WITH, EQUAL), small, large)
        # The first batch is not scored, so its error must have no influence.
        return {
            key: MethodRun(np.array([999.0, error, error]))
            for key, error in zip(keys, errors, strict=True)
        }

    seed = {scenario: runs(scenario) for scenario in SCENARIOS}
    result = FusionResult((1,), [seed], slice(1, 3), slice(2, 3), fusion)
    choices = list(result.choices.values())
    # Divided by equal weights: (7 * 0.4 + 0.9) / 8 = 0.4625 and (7 * 0.5 + 0.1) / 8 = 0.45.
    assert [choice.setting.step for choice in choices] == [0.5, 0.1, 0.5]
    assert choices[2].criterion == pytest.approx(0.45)
    # Mean errors: (7 * 5 + 10) / 8 = 5.625 and (7 * 10 + 100) / 8 = 21.25.
    assert result.delta == pytest.approx(0.02 * (21.25 - 5.625))


# --- The whole check on small data ---


def test_only_development_seeds_are_used(checked):
    result, used_seeds = checked
    assert used_seeds == {1, 2}
    assert result.seeds == (1, 2)


def test_scored_batches_are_translated_to_the_stream(checked):
    result, _ = checked
    assert (result.scored, result.after_change) == (slice(8, 24), slice(14, 19))


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"first_scored_batch": 23}, "batch 23 belongs to the warm-up"),
        ({"batches_after_change": 11}, "batches 30-40 after the change are not all scored"),
        ({"last_scored_batch": 40}, "batch 40 is not in the Stream"),
    ],
)
def test_wrong_scored_batches_stop_the_check(values, message):
    with pytest.raises(ValueError, match=message):
        run_check(SETTINGS, replace(FUSION, **values))


def test_equal_weights_agree_with_the_base_model_check(checked):
    result, _ = checked
    # The same data, models and method, calculated by the earlier check.
    with pytest.warns(match="Maximum iterations"):
        earlier = base_model_check.run_check(SETTINGS)
    for scenario in SCENARIOS:
        errors = result.batch_errors(Key(WITHOUT, EQUAL), scenario)
        np.testing.assert_allclose(errors, earlier.batch_errors[scenario][:, :, 4])


def test_every_method_has_errors_and_proper_weights(checked):
    result, _ = checked
    for runs in result.runs:
        for scenario in SCENARIOS:
            assert len(runs[scenario]) == 4 + 2 + 1 + 3 * 2 + 1
            for key, method in runs[scenario].items():
                assert method.errors.shape == (24,)
                assert (method.weights is None) == (key.method == SHARE)
                assert (method.parameters is None) == (key.correction == WITHOUT)
                if method.weights is not None:
                    np.testing.assert_allclose(method.weights.sum(axis=1), 1)


def test_only_methods_that_adapt_move_the_weights(checked):
    result, _ = checked
    for scenario in SCENARIOS:
        for name in (*fusion_check.SHORT_NAMES, EQUAL, FIXED):
            assert np.all(result.movement(Key(WITH, name), scenario) == 0)
        assert np.all(result.movement(result.step, scenario) > 0)
        # The fixed weights are ready exactly when the scored batches begin.
        weights = result.weights(Key(WITH, FIXED), scenario)
        np.testing.assert_allclose(weights[:, :8], 0.25)
        assert not np.allclose(weights[:, 8], 0.25)


def test_all_methods_agree_before_the_change(checked):
    result, _ = checked
    for scenario in SCENARIOS:
        for key in result.reported:
            np.testing.assert_array_equal(
                result.batch_errors(key, scenario)[:, :14],
                result.batch_errors(key, "no_drift")[:, :14],
            )


def test_several_processes_give_the_same_result(checked):
    result, _ = checked
    parallel = run_check(SETTINGS, FUSION, workers=2)
    for key in result.reported:
        np.testing.assert_array_equal(
            parallel.batch_errors(key, "both"), result.batch_errors(key, "both")
        )


def test_tables_agree_with_the_runs(checked, tmp_path):
    result, _ = checked
    tables = {path.name: path for path in save_tables(result, tmp_path)}

    rows = read_table(tables["methods.csv"])
    assert len(rows) == len(result.reported) * (len(SCENARIOS) + 3)
    step = [r for r in rows if r["metoda"] == str(result.step.method) and r["korekta"] == WITH]
    by_scenario = {row["scenariusz"]: row for row in step}
    column = "nadwyżka błędu w paczkach 24-39"
    errors = result.batch_errors(result.step, "both")
    assert float(by_scenario["both"][column]) == pytest.approx(errors[:, 8:24].mean(), abs=1e-6)
    after = float(by_scenario["both"]["nadwyżka błędu w 5 paczkach po zmianie"])
    assert after == pytest.approx(errors[:, 14:19].mean(), abs=1e-6)
    single = [float(by_scenario[s][column]) for s in SCENARIOS]
    without_partial = [float(by_scenario[s][column]) for s in SCENARIOS if s != "concept_partial"]
    assert float(by_scenario["średnia z 8 scenariuszy"][column]) == pytest.approx(
        np.mean(single), abs=2e-6
    )
    assert float(by_scenario["średnia bez concept_partial"][column]) == pytest.approx(
        np.mean(without_partial), abs=2e-6
    )

    rows = read_table(tables["grid.csv"])
    assert [row["korekta"] for row in rows] == [WITH] * 2 + [WITHOUT] * 2 + [UNSEEN] * 2
    best = min(rows[:2], key=lambda row: float(row["średnia z 8 scenariuszy"]))
    chosen = StepSetting(int(best["okno"]), float(best["krok"]))
    assert chosen == result.step.method

    rows = read_table(tables["correction_parameters.csv"])
    # Seven methods with the correction and one that does not see it. 24 fits per seed.
    assert len(rows) == 8 * len(SCENARIOS)
    assert {row["liczba dopasowań"] for row in rows} == {"48"}
    assert len(read_table(tables["choices.csv"])) == 3
    assert len(read_table(tables["comparisons.csv"])) == 6 * (len(SCENARIOS) + 3)


def test_figures_and_summary_are_ready_to_read(checked, tmp_path):
    result, _ = checked
    paths = save_figures(result, SETTINGS, tmp_path)
    assert [path.name for path in paths] == [f"{scenario}.png" for scenario in SCENARIOS]
    assert all(path.stat().st_size > 0 for path in paths)

    text = summary(result)
    assert "Ziarna rozwojowe: 1-2" in text
    assert str(result.step.method) in text
