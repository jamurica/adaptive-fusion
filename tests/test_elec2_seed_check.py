from dataclasses import replace

import numpy as np
import pytest
from helpers import SMALL_GRIDS
from test_elec2_check import ELEC2, SETTINGS, TABLE, read_tables, synthetic_names

from adaptive_fusion import elec2_seed_check
from adaptive_fusion.elec2_check import run_base_models, run_check
from adaptive_fusion.elec2_data import DAY, to_data
from adaptive_fusion.elec2_seed_check import (
    CHOSEN_AGAIN,
    KEPT,
    SeedCheck,
    frozen_grids,
    run_seeds,
    save_tables,
    summary,
)
from adaptive_fusion.fusion_check import EQUAL, FIXED, WITH, Key

# The small MLP has only 50 iterations to keep the tests fast, so it is expected not to finish.
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

VERSION = "levels"
DATA = to_data({name: values[: 40 * DAY] for name, values in TABLE.items()})


@pytest.fixture(scope="module")
def checks():
    return run_seeds(DATA, SETTINGS, VERSION, synthetic_names())


@pytest.fixture(scope="module")
def check(checks):
    return checks[KEPT]


@pytest.mark.parametrize("variant", [KEPT, CHOSEN_AGAIN])
def test_the_first_seed_gives_the_main_check(checks, variant):
    check = checks[variant]
    main = run_check(DATA, SETTINGS, synthetic_names())[VERSION]
    assert check.seeds == (3, 4, 5)
    for key, run in main.runs.items():
        np.testing.assert_array_equal(check.main.runs[key].forecast, run.forecast)
    assert check.delta == main.delta
    assert check.gains[0] == main.gain_from_change
    assert (check.answers[0], check.answers_of_new_choices[0]) == (main.change_was_needed,) * 2


def test_only_the_random_numbers_of_the_models_change(check):
    columns = [result.base.stream.P.T for result in check.results]
    for other in columns[1:]:
        np.testing.assert_allclose(other[0], columns[0][0])  # logistic regression draws nothing
        for model in (1, 3):
            assert not np.array_equal(other[model], columns[0][model])
    # The settings of the models, the drawn blocks and delta stay as in the main check.
    assert all(result.base.chosen == check.main.base.chosen for result in check.results)
    assert all(result.settings.config.seed == 3 for result in check.results)
    assert check.same_choice[0]


def test_the_variants_differ_only_if_the_validation_chooses_other_settings(monkeypatch):
    chosen = []

    def with_other_choice(data, settings, version, map_function):
        """Pretend that seed 4 chooses the first setting of every grid."""
        grids = settings.model_grids
        if settings.config.seed == 4 and grids == SMALL_GRIDS:
            first = {name: {k: v[0] for k, v in vars(grids)[name].items()} for name in vars(grids)}
            grids = frozen_grids(first)
        base = run_base_models(data, replace(settings, model_grids=grids), version, map_function)
        chosen.append((settings.config.seed, base.chosen))
        return base

    monkeypatch.setattr(elec2_seed_check, "run_base_models", with_other_choice)
    settings = replace(SETTINGS, elec2=replace(ELEC2, model_seeds=2))
    checks = run_seeds(DATA, settings, VERSION, synthetic_names())
    check, again = checks[KEPT], checks[CHOSEN_AGAIN]
    main = check.main.base.chosen
    assert [seed for seed, _ in chosen] == [3, 4, 4]  # seed 4 is fitted again
    assert chosen[1][1] != main and chosen[2][1] == main
    assert check.results[1].base.chosen == main
    assert again.results[1].base.chosen == chosen[1][1]
    assert again.results[0] is check.results[0]
    # Delta and the setting of the constant step come from the main seed in both variants.
    assert (again.delta, again.main.step) == (check.delta, check.main.step)
    assert check.same_choice == again.same_choice == [True, False]


def made_up_check(check, step_errors, fixed_errors, equal_errors):
    """Return a check in which the squared error of every row is given for every seed."""
    y, fixed, equal = check.main.base.stream.y, Key(WITH, FIXED), Key(WITH, EQUAL)
    results = []
    errors = zip(check.results, step_errors, fixed_errors, equal_errors, strict=True)
    for result, step, other, same in errors:
        runs = dict(result.runs)
        for key in result.keys("stały krok"):
            runs[key] = replace(runs[key], forecast=np.abs(y - np.sqrt(step)))
        runs[fixed] = replace(runs[fixed], forecast=np.abs(y - np.sqrt(other)))
        runs[equal] = replace(runs[equal], forecast=np.abs(y - np.sqrt(same)))
        results.append(replace(result, runs=runs))
    return SeedCheck(check.version, check.variant, check.seeds, results, check.same_choice)


def test_spread_wins_and_answers_match_hand_calculation(check, tmp_path):
    changed = made_up_check(check, [0.10, 0.12, 0.14], [0.11, 0.11, 0.16], [0.13, 0.13, 0.14])
    tables = read_tables(save_tables(changed, tmp_path))
    # The first row of every method holds the setting chosen on Elec2.
    rows = {row["metoda"]: row for row in reversed(tables["methods.csv"])}
    row = rows[FIXED]
    assert float(row["Brier Score, obecne ziarno"]) == pytest.approx(0.11)
    assert float(row["średni Brier Score"]) == pytest.approx(0.38 / 3, abs=1e-6)
    # Deviations from the mean are -1/60, -1/60 and 2/60.
    assert float(row["odchylenie standardowe między ziarnami"]) == pytest.approx(
        np.sqrt(6 / 3600 / 2), abs=1e-6
    )
    # Fixed weights minus the constant step: 0.01, -0.01 and 0.02.
    assert float(row["średnia różnica względem stałego kroku"]) == pytest.approx(0.02 / 3, abs=1e-6)
    spread = np.std([0.01, -0.01, 0.02], ddof=1)
    assert float(row["odchylenie różnicy"]) == pytest.approx(spread, abs=1e-6)
    assert float(row["odchylenie różnicy podzielone przez deltę"]) == pytest.approx(
        spread / changed.delta, abs=1e-6
    )
    assert row["ziarna z mniejszym błędem niż stały krok"] == "1"
    assert rows["stały krok"]["ziarna z mniejszym błędem niż stały krok"] == ""

    # The constant step beats fixed weights for the first and the third seed, but in the third one
    # it is only as good as equal weights.
    assert changed.old_answers == [True, False, True]
    assert changed.answers == changed.answers_of_new_choices == [True, False, False]
    answers = [row["odpowiedź jak dla obecnego ziarna"] for row in tables["seeds.csv"]]
    assert answers == ["tak", "nie", "nie"]
    old = [row["odpowiedź według starej zasady"] for row in tables["seeds.csv"]]
    assert old == ["tak", "nie", "tak"]
    assert "odpowiedzi „tak”: 1 z 3, według starszej zasady 2 z 3" in summary(changed)


def test_tables_and_summary_agree_with_the_runs(check, tmp_path):
    tables = read_tables(save_tables(check, tmp_path))
    assert sorted(tables) == ["base_models.csv", "errors.csv", "methods.csv", "seeds.csv"]
    assert len(tables["methods.csv"]) == len(check.main.main_rows)
    assert [row["ziarno"] for row in tables["seeds.csv"]] == ["3", "4", "5"]
    equal = next(row for row in tables["errors.csv"] if row["ustawienie"] == EQUAL)
    for seed, result in zip(check.seeds, check.results, strict=True):
        assert float(equal[f"ziarno {seed}"]) == pytest.approx(
            result.error(Key(WITH, EQUAL)), abs=1e-6
        )
    models = {row["model bez korekty"]: row for row in tables["base_models.csv"]}
    assert float(models["LR"]["odchylenie standardowe między ziarnami"]) == pytest.approx(0)
    assert float(models["RF"]["odchylenie standardowe między ziarnami"]) > 0
    assert "ziarna modeli 3-5" in summary(check)
    assert "ustawienia modeli jak dziś" in summary(check)


def test_the_test_period_is_not_read(tmp_path):
    with pytest.raises(SystemExit, match="Brakuje pliku"):
        elec2_seed_check.main(data_path=tmp_path / "missing.csv")
    with pytest.raises(ValueError, match="must end with the tuning period"):
        run_seeds(to_data(TABLE), SETTINGS, VERSION, synthetic_names())
