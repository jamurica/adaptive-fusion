import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from helpers import SMALL_DATA, SMALL_GRIDS, SMALL_SPLIT

from adaptive_fusion import base_model_check
from adaptive_fusion.base_model_check import (
    Settings,
    assumption_holds,
    best_fixed_weights,
    compared_batches,
    edge_values,
    find_best,
    find_mix_gain,
    load_settings,
    run_check,
    save_tables,
    summary,
)
from adaptive_fusion.base_model_figures import save_error_figures
from adaptive_fusion.config import Config, SeedSets
from adaptive_fusion.synthetic import SCENARIOS, generate

DEFAULT_CONFIG = Path(__file__).parents[1] / "config" / "default.toml"
SETTINGS = Settings(
    config=Config(seed=0, batch_size=10),
    synthetic=SMALL_DATA,
    split=SMALL_SPLIT,
    seeds=SeedSets(development_first=1, development_last=2, test_first=3, test_last=4),
    grids=SMALL_GRIDS,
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
        # The small MLP has only 50 iterations, so its warnings are expected.
        with pytest.warns(match="Maximum iterations"):
            result = run_check(SETTINGS)
    return result, used_seeds


def errors_with_best(before, after):
    """Return errors of shape (seeds, 2, 5), where the given models are the best in each seed."""
    errors = np.full((len(before), 2, 5), 0.3)
    errors[:, :, 4] = 0.0  # equal weights are not a single model and must be ignored
    for seed, models in enumerate(zip(before, after, strict=True)):
        errors[seed, [0, 1], models] = 0.1
    return errors


# --- The assumption, on numbers written by hand ---


def test_best_model_is_compared_on_average_and_in_single_seeds():
    best = find_best(errors_with_best(before=[3] * 10, after=[0] * 8 + [3] * 2))
    assert (best.before, best.after, best.changed_seeds) == ("MLP", "LR", 8)
    assert best.is_replaced

    # The best model still changes on average, but only in 7 seeds.
    best = find_best(errors_with_best(before=[3] * 10, after=[0] * 7 + [3] * 3))
    assert (best.before, best.after, best.changed_seeds) == ("MLP", "LR", 7)
    assert not best.is_replaced

    # It changes in every seed, but on average the same model is the best one.
    errors = errors_with_best(before=[1, 2] * 5, after=[2, 1] * 5)
    errors[:, :, 1] -= 0.01
    best = find_best(errors)
    assert (best.before, best.after, best.changed_seeds) == ("RF", "RF", 10)
    assert not best.is_replaced


def test_assumption_needs_all_three_scenarios_in_which_the_product_disappears():
    replaced = find_best(errors_with_best([3] * 10, [0] * 10))
    same = find_best(errors_with_best([3] * 10, [3] * 10))
    best = {scenario: same for scenario in SCENARIOS}
    best |= {name: replaced for name in ("concept_sudden", "concept_gradual", "both")}

    assert assumption_holds(best)
    for scenario in ("concept_sudden", "concept_gradual", "both"):
        assert not assumption_holds({**best, scenario: same})


def mix_gain(better_seeds, error=0.04, worse_error=0.06):
    """Compare weights that beat half of the best model, whose error is 0.1, only in some seeds."""
    errors = np.array([error] * better_seeds + [worse_error] * (10 - better_seeds))
    # The last column holds equal weights, which are not a single model and must be ignored.
    models = np.tile([0.1, 0.2, 0.3, 0.1, 0.0], (10, 1))
    return find_mix_gain(np.full((10, 4), 0.25), errors, models)


def test_mix_must_be_twice_as_good_on_average_and_in_single_seeds():
    gain = mix_gain(better_seeds=8)
    assert (gain.better_seeds, gain.n_seeds) == (8, 10)
    assert gain.fixed_error == pytest.approx(0.044)
    assert gain.single_error == pytest.approx(0.1)
    assert gain.is_confirmed

    # Good enough on average, but only in 7 seeds.
    gain = mix_gain(better_seeds=7)
    assert gain.error_share < 0.5
    assert not gain.is_confirmed

    # Good enough in 8 seeds, but not on average.
    gain = mix_gain(better_seeds=8, worse_error=0.1)
    assert gain.better_seeds == 8
    assert not gain.is_confirmed


# --- The best fixed weights ---


def test_best_fixed_weights_match_hand_calculation():
    # w1^2 + 3 * (1 - w1)^2 is the smallest for w1 = 0.75.
    weights, error = best_fixed_weights(np.diag([1.0, 3.0]))
    np.testing.assert_allclose(weights, [0.75, 0.25])
    assert error == pytest.approx(0.75)


def test_a_model_that_would_need_a_negative_weight_gets_zero():
    # Without the sign condition the solution would be (1.5, -0.5).
    weights, error = best_fixed_weights(np.array([[1.0, 2.0], [2.0, 5.0]]))
    np.testing.assert_allclose(weights, [1, 0], atol=1e-12)
    assert error == pytest.approx(1)


def test_a_perfect_model_gets_the_whole_weight():
    E = np.random.default_rng(0).normal(size=(200, 4))
    E[:, 2] = 0
    weights, error = best_fixed_weights(E.T @ E / len(E))
    np.testing.assert_allclose(weights, [0, 0, 1, 0], atol=1e-9)
    assert error == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("identical", [False, True])
@pytest.mark.parametrize("seed", range(10))
def test_no_point_of_a_grid_is_better_than_the_best_fixed_weights(seed, identical):
    rng = np.random.default_rng(seed)
    # The mixing matrix makes the errors of the models dependent, 0.05 gives them a realistic size.
    E = 0.05 * rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4))
    if identical:
        E[:, 3] = E[:, 0]
    R = E.T @ E / len(E)
    weights, error = best_fixed_weights(R)

    steps = 20
    parts = [w for w in product(range(steps + 1), repeat=4) if sum(w) == steps]
    grid = np.array(parts) / steps
    grid_errors = np.einsum("ij,jk,ik->i", grid, R, grid)

    assert np.all(weights >= 0)
    assert weights.sum() == pytest.approx(1)
    assert error == pytest.approx(np.mean((E @ weights) ** 2))
    assert error <= grid_errors.min() + 1e-12
    # The grid is dense, so its best point cannot be much worse either.
    assert grid_errors.min() <= error + R.max() * 4 / steps


def test_default_settings_compare_the_agreed_batches():
    settings = load_settings(DEFAULT_CONFIG)
    for scenario in SCENARIOS:
        after = range(170, 200) if scenario == "concept_gradual" else range(150, 200)
        assert compared_batches(scenario, settings) == (range(80, 150), after)


def test_a_change_right_after_training_leaves_nothing_to_compare():
    settings = replace(SETTINGS, synthetic=replace(SMALL_DATA, change_batch=16))
    with pytest.raises(ValueError, match="no batches to compare"):
        compared_batches("concept_sudden", settings)


def test_values_at_the_edge_of_a_grid_are_reported():
    assert edge_values("logistic_regression", {"C": 1}, SMALL_GRIDS) == ["C"]
    wider = replace(SMALL_GRIDS, logistic_regression={"C": [0.1, 1, 10]})
    assert edge_values("logistic_regression", {"C": 1}, wider) == []
    # A setting with a single value or with names has no edge.
    forest = {"n_estimators": 10, "min_samples_leaf": 5, "max_features": "all"}
    assert edge_values("random_forest", forest, SMALL_GRIDS) == []


# --- The whole check on small data ---


def test_only_development_seeds_are_used(checked):
    result, used_seeds = checked
    assert used_seeds == {1, 2}
    assert result.seeds == (1, 2)


def test_period_errors_agree_with_batch_errors(checked):
    result, _ = checked
    # Batches 16-29 and 30-39 of the full data are batches 0-13 and 14-23 of the Stream.
    for scenario in SCENARIOS:
        first_after = 18 if scenario == "concept_gradual" else 14
        errors, batches = result.period_errors[scenario], result.batch_errors[scenario]
        assert batches.shape == (2, 24, 5)
        np.testing.assert_allclose(errors[:, 0], batches[:, :14].mean(axis=1))
        np.testing.assert_allclose(errors[:, 1], batches[:, first_after:].mean(axis=1))


def test_scenarios_agree_before_the_change(checked):
    result, _ = checked
    for scenario in SCENARIOS:
        np.testing.assert_array_equal(
            result.batch_errors[scenario][:, :14], result.batch_errors["no_drift"][:, :14]
        )
    after = (slice(None), slice(14, None))
    np.testing.assert_array_equal(
        result.batch_errors["unused_feature"][after], result.batch_errors["no_drift"][after]
    )


def test_correlations_form_a_proper_matrix(checked):
    result, _ = checked
    for matrices in result.correlations.values():
        assert matrices.shape == (2, 2, 4, 4)
        np.testing.assert_allclose(np.diagonal(matrices, axis1=2, axis2=3), 1)
        np.testing.assert_allclose(matrices, np.swapaxes(matrices, 2, 3))


def test_best_fixed_weights_are_not_worse_than_any_model_or_equal_weights(checked):
    result, _ = checked
    for scenario in SCENARIOS:
        weights, errors = result.fixed_weights[scenario], result.fixed_errors[scenario]
        assert weights.shape == (2, 2, 4)
        assert np.all(weights >= 0)
        np.testing.assert_allclose(weights.sum(axis=2), 1)
        assert np.all(errors[:, :, None] <= result.period_errors[scenario] + 1e-12)


def test_unfinished_trainings_are_counted_and_reported(checked):
    result, _ = checked
    # The MLP is fitted for 2 seeds with 2 settings and then once more per seed.
    assert result.unfinished == 6
    assert "Uczenia przerwane limitem iteracji: 6" in summary(result, SETTINGS)


def test_tables_and_figures_are_saved(checked, tmp_path):
    result, _ = checked
    tables = {path.name: path for path in save_tables(result, SETTINGS, tmp_path)}
    with open(tables["excess_error.csv"], encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(SCENARIOS) * 2 * 5
    expected = result.period_errors["no_drift"][:, 0, 0].mean()
    assert rows[0]["model"] == "LR"
    assert float(rows[0]["średnia nadwyżka błędu"]) == pytest.approx(expected, abs=1e-6)

    with open(tables["fixed_weights.csv"], encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(SCENARIOS) * 2
    expected = result.fixed_weights["no_drift"][:, 0, 3].mean()
    assert float(rows[0]["średnia waga MLP"]) == pytest.approx(expected, abs=1e-4)

    means = {scenario: errors.mean(axis=0) for scenario, errors in result.batch_errors.items()}
    paths = save_error_figures(means, 16, 2, SMALL_DATA, tmp_path)
    assert [path.name for path in paths] == [f"{scenario}.png" for scenario in SCENARIOS]
    assert all(path.stat().st_size > 0 for path in paths)
