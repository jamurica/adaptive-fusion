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
    MAIN_SEED,
    NEGLIGIBLE,
    NOT_SHOWN,
    YES,
    SeedCheck,
    always,
    compare_errors,
    compare_seeds,
    frozen_comparisons,
    frozen_grids,
    recent_share_comparisons,
    run_seeds,
    save_tables,
    save_verdict,
    summary,
    verdict_summary,
)
from adaptive_fusion.fusion_check import EQUAL, FIXED, WITH, WITHOUT, Key
from adaptive_fusion.real_check import block_bootstrap, draw_blocks, seed_bootstrap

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


# --- One answer for all seeds ---


def test_common_interval_on_an_example_calculated_by_hand():
    # The blocks are as long as the data, so only the seeds are drawn. The means of the seeds,
    # weighted by the sizes, are (1 * 0 + 3 * 4) / 4 = 3 and (1 * 4 + 3 * 0) / 4 = 1. Two draws of
    # a seed give 1, 2 or 3.
    values, sizes = np.array([[0.0, 4.0], [4.0, 0.0]]), np.array([1, 3])
    assert seed_bootstrap(values, 2, 400, seed=1, sizes=sizes) == pytest.approx((2, 1, 3))


def test_common_interval_matches_a_plain_loop():
    rng = np.random.default_rng(5)
    values, sizes = rng.normal(size=(4, 12)), rng.integers(50, 600, size=12)
    drawn = draw_blocks(12, 3, 50, seed=7)
    seeds = np.random.default_rng([7, 1]).integers(0, 4, size=(50, 4))
    means = []
    for batches, chosen in zip(drawn, seeds, strict=True):
        own = [np.sum((values[s] * sizes)[batches]) / np.sum(sizes[batches]) for s in chosen]
        means.append(np.mean(own))
    expected = np.quantile(means, [0.025, 0.975])
    found = seed_bootstrap(values, 3, 50, seed=7, sizes=sizes)
    assert (found.low, found.high) == pytest.approx(expected)


def test_every_draw_takes_the_same_batches_for_all_seeds():
    values = np.random.default_rng(2).normal(size=20)
    alone = block_bootstrap(values, 5, 300, seed=1)
    # With other batches for every seed ten equal seeds would give a narrower interval.
    for n_seeds in (1, 10):
        found = seed_bootstrap(np.tile(values, (n_seeds, 1)), 5, 300, seed=1)
        assert (found.low, found.high) == pytest.approx(alone)


@pytest.mark.parametrize(
    ("step", "fixed", "equal", "text"),
    [
        ([0.10, 0.10, 0.10], [0.11, 0.12, 0.13], [0.13, 0.13, 0.13], YES),
        # The gain over fixed weights is clear, but delta is at least 0.3% of 0.13.
        ([0.10, 0.10, 0.10], [0.1001] * 3, [0.13, 0.13, 0.13], NEGLIGIBLE),
        ([0.10, 0.10, 0.10], [0.13, 0.13, 0.13], [0.1001] * 3, NEGLIGIBLE),
        # One of the three seeds is worse. It is drawn three times in 1 of 27 draws.
        ([0.10, 0.12, 0.10], [0.11, 0.11, 0.11], [0.13, 0.13, 0.13], NOT_SHOWN),
        ([0.10, 0.10, 0.10], [0.13, 0.13, 0.13], [0.10, 0.10, 0.10], NOT_SHOWN),
    ],
)
def test_one_answer_for_all_seeds(check, step, fixed, equal, text):
    changed = made_up_check(check, step, fixed, equal)
    verdict = changed.verdict()
    assert verdict.text == text
    assert verdict.from_fixed.value == pytest.approx(np.mean(step) - np.mean(fixed))
    assert verdict.from_equal.value == pytest.approx(np.mean(step) - np.mean(equal))
    assert text in verdict_summary(changed)


def test_the_step_is_chosen_again_for_every_seed(check):
    # The best window is the first one for the first seed and the other one for the rest.
    y, results = check.main.base.stream.y, []
    for i, result in enumerate(check.results):
        runs = dict(result.runs)
        for j, key in enumerate(result.keys("stały krok")):
            error = 0.10 if (j == 0) == (i == 0) else 0.12
            runs[key] = replace(runs[key], forecast=np.abs(y - np.sqrt(error)))
        results.append(replace(result, runs=runs))
    changed = SeedCheck(check.version, check.variant, check.seeds, results, check.same_choice)
    assert changed.pooled(lambda result: result.step).value == pytest.approx(0.10)
    kept = changed.pooled(always(changed.main.step))
    assert kept.value == pytest.approx((0.10 + 0.12 + 0.12) / 3)
    alone = changed.pooled(always(changed.main.step), seeds=MAIN_SEED)
    assert alone.value == pytest.approx(0.10)


def test_the_answer_can_be_repeated_from_the_saved_errors(check, tmp_path):
    tables = read_tables(save_verdict(check, tmp_path, [4, 2]))
    rows = tables["batch_errors.csv"]
    assert len(rows) == 3 * 16
    sizes = np.array([int(row["obserwacje"]) for row in rows]).reshape(3, 16)
    step, equal = (
        np.array([float(row[name]) for row in rows]).reshape(3, 16)
        for name in ("stały krok wybrany dla ziarna", EQUAL)
    )
    verdict = check.verdict()
    assert seed_bootstrap(step - equal, 4, 200, 3, sizes[0]) == pytest.approx(verdict.from_equal)
    main = tables["verdict.csv"][0]
    assert float(main["stały krok minus równe wagi"]) == pytest.approx(
        verdict.from_equal.value, abs=1e-6
    )
    assert main["czy zmienianie wag było potrzebne"] == verdict.text
    assert [row["długość bloku"] for row in tables["verdict.csv"]] == ["4", "4", "4", "4", "2"]


def test_seeds_with_a_clearly_smaller_error_are_counted(check):
    zeros, unsure = np.zeros(24), np.tile([1.0, -1.0], 12)
    errors = dict(zip(map(id, check.results), (zeros - 1, zeros, unsure), strict=True))
    found = compare_errors(check, "x", lambda result: errors[id(result)], lambda result: zeros)
    assert (found.n_better, found.n_seeds) == (1, 3)
    assert found.main_seed == pytest.approx((-1, -1, -1))
    assert found.all_seeds.value == pytest.approx(-1 / 3)


def test_methods_are_compared_with_the_recent_share(check):
    result = check.main
    y = result.base.stream.y.reshape(-1, DAY)
    # The correction in these tests remembers 3 batches.
    share = np.array([y[t - 3 : t].mean() for t in range(8, 24)])
    expected = np.mean((share[:, None] - y[8:]) ** 2)
    found = {c.name: c for c in recent_share_comparisons(check)}
    assert list(found) == ["LR", "RF", "XGB", "MLP", EQUAL, "najlepszy stały krok"]
    for name in ("RF", EQUAL):
        assert found[name].main_seed.value == pytest.approx(
            result.error(Key(WITH, name)) - expected
        )
    step = found["najlepszy stały krok"]
    assert step.all_seeds.value == pytest.approx(
        np.mean([r.error(r.step) for r in check.results]) - expected
    )


def test_frozen_step_divides_the_gain_of_the_constant_step(check):
    result = check.main
    usual, frozen = result.runs[result.step], result.frozen_step
    np.testing.assert_array_equal(frozen.weights[:9], usual.weights[:9])
    np.testing.assert_array_equal(frozen.weights[8:], [frozen.weights[8]] * 16)
    later, start, start_equal = frozen_comparisons(check)
    verdict = check.verdict()
    total = later.all_seeds.value + start.all_seeds.value
    assert total == pytest.approx(verdict.from_fixed.value)
    total = later.all_seeds.value + start_equal.all_seeds.value
    assert total == pytest.approx(verdict.from_equal.value)


def test_plain_mean_over_batches_is_different_from_the_mean_over_rows(check):
    results = []
    for result in check.results:
        changed = replace(result)
        # Pretend that the first half of the batches has three times as many rows.
        vars(changed)["sizes"] = np.repeat([3, 1], [16, 8]) * 48
        results.append(changed)
    other = SeedCheck(check.version, check.variant, check.seeds, results, check.same_choice)
    equal = always(Key(WITH, EQUAL))
    errors = np.array([r.batch_errors(Key(WITH, EQUAL))[8:] for r in check.results]).mean(axis=0)
    weighted = np.average(errors, weights=np.repeat([3, 1], 8))
    assert other.pooled(equal).value == pytest.approx(weighted)
    assert other.pooled(equal, by_batch=True).value == pytest.approx(errors.mean())


def test_best_step_without_the_correction_comes_from_the_same_settings(check):
    main = check.main
    errors = {key.method: main.error(Key(WITHOUT, key.method)) for key in main.keys("stały krok")}
    assert main.step_without == Key(WITHOUT, min(errors, key=errors.get))


def test_one_variant_can_be_left_out(checks):
    ready = dict(zip((3, 4, 5), checks[CHOSEN_AGAIN].results, strict=True))
    found = compare_seeds(
        SETTINGS,
        VERSION,
        (3, 4, 5),
        lambda settings: ready[settings.config.seed].base,
        lambda base: next(r for r in ready.values() if r.base is base),
        variants=[CHOSEN_AGAIN],
    )
    assert list(found) == [CHOSEN_AGAIN]
    assert found[CHOSEN_AGAIN].results == checks[CHOSEN_AGAIN].results


def test_the_test_period_is_not_read(tmp_path):
    with pytest.raises(SystemExit, match="Brakuje pliku"):
        elec2_seed_check.main(data_path=tmp_path / "missing.csv")
    with pytest.raises(ValueError, match="must end with the tuning period"):
        run_seeds(to_data(TABLE), SETTINGS, VERSION, synthetic_names())
