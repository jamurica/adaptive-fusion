import math
from itertools import product
from pathlib import Path

import pytest

from adaptive_fusion.config import (
    BankSettings,
    Config,
    Elec2Settings,
    FusionSettings,
    MethodGrids,
    ModelGrids,
    NbaSettings,
    SeedSets,
    SplitSettings,
    SyntheticSettings,
    load_bank_settings,
    load_config,
    load_elec2_settings,
    load_fusion_settings,
    load_method_grids,
    load_model_grids,
    load_nba_settings,
    load_seed_sets,
    load_split_settings,
    load_synthetic_settings,
)

DEFAULT_CONFIG = Path(__file__).parents[1] / "config" / "default.toml"
SYNTHETIC = {
    "n_batches": 200,
    "change_batch": 150,
    "gradual_batches": 20,
    "data_shift": 1.5,
    "concept_strength": 0.5,
    "partial_strength": 0.3,
    "class_share_after": 0.2,
}
SPLIT = {"training_share": 0.4, "tuning_share": 0.2, "test_share": 0.4, "validation_share": 0.25}
SEEDS = {
    "development_first": 1000,
    "development_last": 1009,
    "test_first": 5000,
    "test_last": 5099,
}
GRIDS = {
    "logistic_regression": {"C": [0.01, 0.1, 1, 10]},
    "random_forest": {
        "n_estimators": [300],
        "min_samples_leaf": [5, 20],
        "max_features": ["sqrt", "all"],
    },
    "xgboost": {"learning_rate": [0.05], "max_depth": [2, 4], "n_estimators": [100, 300]},
    "mlp": {"neurons": [8, 32], "alpha": [0.01, 1], "max_iter": [1000]},
}


FUSION = {
    "correction_window": 12,
    "first_scored_batch": 120,
    "last_scored_batch": 199,
    "batches_after_change": 20,
    "constant_step_windows": [2, 4, 8, 32],
    "constant_step_sizes": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5],
}


def test_default_file_is_loaded():
    assert load_config(DEFAULT_CONFIG) == Config(seed=42, batch_size=50, label_delay=0)


def test_only_seed_is_required(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("seed = 7")
    assert load_config(path) == Config(seed=7, batch_size=50, label_delay=0)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"batch_size": 0}, "batch_size must be at least 1"),
        ({"label_delay": -1}, "label_delay must be at least 0"),
        ({"seed": -1}, "seed must be at least 0"),
        ({"batch_size": 50.0}, "batch_size must be an integer"),
        ({"label_delay": True}, "label_delay must be an integer"),
    ],
)
def test_invalid_values_are_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        Config(**{"seed": 1, **values})


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("seed = 1\nbatchsize = 10", "unknown config fields: batchsize"),
        ("batch_size = 10", "'seed' is missing"),
    ],
)
def test_invalid_files_are_rejected(tmp_path, text, message):
    path = tmp_path / "config.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_default_synthetic_settings_are_loaded():
    assert load_synthetic_settings(DEFAULT_CONFIG) == SyntheticSettings(batch_size=50, **SYNTHETIC)


def test_synthetic_batch_size_comes_from_the_main_part_of_the_file(tmp_path):
    path = tmp_path / "config.toml"
    section = "\n".join(f"{name} = {value}" for name, value in SYNTHETIC.items())
    path.write_text(f"seed = 1\nbatch_size = 10\n[synthetic]\n{section}")
    assert load_synthetic_settings(path).batch_size == 10


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"batch_size": 0}, "batch_size must be at least 1"),
        ({"n_batches": 200.0}, "n_batches must be an integer"),
        ({"change_batch": 0}, "change_batch must be at least 1"),
        ({"change_batch": 200}, "change_batch must be between 1 and n_batches - 1 = 199"),
        ({"gradual_batches": 0}, "gradual_batches must be at least 1"),
        ({"gradual_batches": 51}, "gradual_batches runs past the end"),
        ({"data_shift": float("nan")}, "data_shift must be a finite number"),
        ({"data_shift": "1.5"}, "data_shift must be a finite number"),
        ({"concept_strength": -0.1}, r"concept_strength must lie in \[0, 1\]"),
        ({"concept_strength": 1.1}, r"concept_strength must lie in \[0, 1\]"),
        ({"partial_strength": -0.1}, r"partial_strength must lie in \[0, 1\], got -0.1"),
        ({"partial_strength": 1.1}, r"partial_strength must lie in \[0, 1\], got 1.1"),
        ({"partial_strength": "0.3"}, "partial_strength must be a finite number"),
        ({"class_share_after": 0.0}, "class_share_after must lie strictly between 0 and 1"),
        ({"class_share_after": 1.0}, "class_share_after must lie strictly between 0 and 1"),
    ],
)
def test_impossible_synthetic_values_are_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        SyntheticSettings(**{"batch_size": 50, **SYNTHETIC, **values})


@pytest.mark.parametrize(
    "values",
    [
        {"gradual_batches": 50},  # the transition ends together with the data
        {"concept_strength": 0},
        {"concept_strength": 1},
        {"partial_strength": 0},
        {"partial_strength": 1},
    ],
)
def test_limit_synthetic_values_are_accepted(values):
    SyntheticSettings(**{"batch_size": 50, **SYNTHETIC, **values})


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("seed = 1", r"section \[synthetic\] is missing"),
        ("seed = 1\n[synthetic]\nn_batches = 5", "missing .* fields: change_batch"),
        ("seed = 1\n[synthetic]\nbatch_size = 5", r"unknown \[synthetic\] fields: batch_size"),
    ],
)
def test_invalid_synthetic_sections_are_rejected(tmp_path, text, message):
    path = tmp_path / "config.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_synthetic_settings(path)


def test_default_split_seeds_and_grids_are_loaded():
    assert load_split_settings(DEFAULT_CONFIG) == SplitSettings(**SPLIT)
    assert load_seed_sets(DEFAULT_CONFIG) == SeedSets(**SEEDS)
    assert load_seed_sets(DEFAULT_CONFIG).development == range(1000, 1010)
    assert load_model_grids(DEFAULT_CONFIG) == ModelGrids(**GRIDS)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"training_share": 0.0, "test_share": 0.8}, "training_share must be positive"),
        ({"tuning_share": -0.2, "test_share": 0.8}, "tuning_share must be positive"),
        ({"test_share": 0.5}, "must add up to 1"),
        ({"test_share": "0.4"}, "test_share must be a finite number"),
        ({"validation_share": 0}, "validation_share must be positive"),
        ({"validation_share": 1.0}, "validation_share must be below 1"),
    ],
)
def test_wrong_shares_are_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        SplitSettings(**{**SPLIT, **values})


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"development_last": 5000}, "development seeds 1000-5000 overlap with test seeds"),
        ({"test_first": 1009}, "overlap"),
        ({"test_first": 0, "test_last": 9999}, "overlap"),
        ({"development_last": 999}, "development_last must be at least development_first = 1000"),
        ({"test_first": -1}, "test_first must be at least 0"),
        ({"test_last": 5099.0}, "test_last must be an integer"),
    ],
)
def test_wrong_seed_sets_are_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        SeedSets(**{**SEEDS, **values})


@pytest.mark.parametrize(
    ("model", "grid", "message"),
    [
        ("logistic_regression", {"C": []}, "logistic_regression.C must be a non-empty list"),
        ("logistic_regression", {"C": 1}, "logistic_regression.C must be a non-empty list"),
        ("logistic_regression", {"C": [1, 0]}, "logistic_regression.C must be positive"),
        ("logistic_regression", {}, r"missing \[base_models.logistic_regression\] fields: C"),
        ("logistic_regression", {"C": [1], "c": [1]}, "unknown .* fields: c"),
        ("random_forest", {**GRIDS["random_forest"], "max_features": ["log2"]}, '"sqrt" or "all"'),
        ("xgboost", {**GRIDS["xgboost"], "max_depth": [2.0]}, "max_depth must be an integer"),
        ("mlp", {**GRIDS["mlp"], "neurons": [0]}, "mlp.neurons must be at least 1"),
        ("mlp", 5, "must be a section"),
    ],
)
def test_wrong_grids_are_rejected(model, grid, message):
    with pytest.raises(ValueError, match=message):
        ModelGrids(**{**GRIDS, model: grid})


def test_default_fusion_settings_are_loaded():
    assert load_fusion_settings(DEFAULT_CONFIG) == FusionSettings(**FUSION)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"correction_window": 0}, "correction_window must be at least 1"),
        ({"last_scored_batch": 119}, "last_scored_batch must be at least 120"),
        ({"batches_after_change": 0}, "batches_after_change must be at least 1"),
        ({"constant_step_windows": []}, "constant_step_windows must be a non-empty list"),
        ({"constant_step_windows": [2, 0]}, "constant_step_windows must be at least 1"),
        ({"constant_step_sizes": 0.5}, "constant_step_sizes must be a non-empty list"),
        ({"constant_step_sizes": [0.0]}, "constant_step_sizes must be positive"),
        ({"constant_step_sizes": [0.5, 1.5]}, r"constant_step_sizes must lie in \(0, 1\]"),
    ],
)
def test_wrong_fusion_settings_are_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        FusionSettings(**{**FUSION, **values})


METHOD_GRIDS = {
    "stacking": {
        "inputs": ["probability", "logit"],
        "C": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6],
    },
    "loss_weighting": {"window": [4, 8, 16, 32], "power": [10, 20, 40, 80, 160, 320]},
    "dma": {
        "forgetting": [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 1],
        "switching": [False, True],
    },
    "qp_bayes": {
        "drift": [0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1],
        "start_variance": [0.01, 0.1],
    },
    "boa": {
        "forgetting": [0, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5],
        "fixed_share": [0, 0.02],
    },
}
# The first grids, with 12 settings per method.
OLD_GRIDS = {
    "stacking": {"inputs": ["probability", "logit"], "C": [0.001, 0.01, 0.1, 1, 10, 100]},
    "loss_weighting": {"window": [4, 8, 16], "power": [20, 40, 80, 160]},
    "dma": {"forgetting": [0.5, 0.7, 0.8, 0.9, 0.95, 0.99], "switching": [False, True]},
    "qp_bayes": {
        "drift": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03],
        "start_variance": [0.01, 0.1],
    },
    "boa": {"forgetting": [0, 0.01, 0.03, 0.05, 0.1, 0.2], "fixed_share": [0, 0.02]},
}


def grid_points(grid):
    return set(product(*grid.values()))


def test_default_method_grids_have_24_settings_and_contain_every_old_one():
    assert load_method_grids(DEFAULT_CONFIG) == MethodGrids(**METHOD_GRIDS)
    for name, grid in METHOD_GRIDS.items():
        assert len(grid_points(grid)) == math.prod(len(values) for values in grid.values()) == 24
        assert len(grid_points(OLD_GRIDS[name])) == 12
        assert grid_points(OLD_GRIDS[name]) < grid_points(grid)
    # Without forgetting there is nothing to switch, so two settings of DMA are the same method.
    different = {(g, switching and g < 1) for g, switching in grid_points(METHOD_GRIDS["dma"])}
    assert len(different) == 23


def test_the_constant_step_has_24_settings_with_every_old_one():
    fusion = load_fusion_settings(DEFAULT_CONFIG)
    grid = set(product(fusion.constant_step_windows, fusion.constant_step_sizes))
    assert len(grid) == 24
    assert set(product([2, 4, 8], [0.05, 0.1, 0.2, 0.5])) < grid


@pytest.mark.parametrize(
    ("method", "changed", "message"),
    [
        ("stacking", {"inputs": ["odds"]}, 'stacking.inputs must be "probability" or "logit"'),
        ("stacking", {"C": [0]}, "stacking.C must be positive"),
        ("loss_weighting", {"window": [0]}, "loss_weighting.window must be at least 1"),
        ("loss_weighting", {"power": []}, "loss_weighting.power must be a non-empty list"),
        ("dma", {"forgetting": [1.1]}, r"dma.forgetting must lie in \(0, 1\]"),
        ("dma", {"switching": [1]}, "dma.switching must be true or false"),
        ("qp_bayes", {"drift": [-0.1]}, "qp_bayes.drift must not be negative"),
        ("qp_bayes", {"start_variance": [0]}, "qp_bayes.start_variance must be positive"),
        ("boa", {"forgetting": [1]}, r"boa.forgetting must lie in \[0, 1\)"),
        ("boa", {"share": [0]}, r"unknown \[comparison.boa\] fields: share"),
    ],
)
def test_wrong_method_grids_are_rejected(method, changed, message):
    with pytest.raises(ValueError, match=message):
        MethodGrids(**{**METHOD_GRIDS, method: {**METHOD_GRIDS[method], **changed}})


ELEC2 = {
    "tuning_batch": 377,
    "first_scored_batch": 440,
    "test_batch": 566,
    "features": {"relative": ["previous_label", "weekend"], "levels": ["price_lag_1", "weekend"]},
    "price_constant": 0.0001,
    "bootstrap_block": 10,
    "bootstrap_samples": 100,
    "model_seeds": 10,
}


def test_default_elec2_settings_are_loaded():
    settings = load_elec2_settings(DEFAULT_CONFIG)
    assert (settings.tuning_batch, settings.first_scored_batch, settings.test_batch) == (
        377,
        440,
        566,
    )
    assert {name: len(names) for name, names in settings.features.items()} == {
        "relative": 9,
        "levels": 11,
    }
    assert settings.price_constant == 0.0001
    assert settings.bootstrap_block == 10
    assert settings.model_seeds == 10


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"tuning_batch": 1}, "tuning_batch must be at least 2"),
        ({"first_scored_batch": 377}, "first_scored_batch must be at least 378"),
        ({"test_batch": 440}, "test_batch must be at least 441"),
        ({"features": ["weekend"]}, "features must be a section with lists"),
        ({"features": {}}, "features must be a section with lists"),
        ({"features": {"levels": []}}, "features.levels must be a non-empty list"),
        ({"features": {"levels": ["weekend", "weekend"]}}, "features.levels must not repeat"),
        ({"price_constant": -0.1}, "price_constant must not be negative"),
        ({"bootstrap_block": 0}, "bootstrap_block must be at least 1"),
        ({"model_seeds": 1}, "model_seeds must be at least 2"),
    ],
)
def test_wrong_elec2_settings_are_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        Elec2Settings(**{**ELEC2, **values})


def test_default_nba_settings_are_loaded():
    settings = load_nba_settings(DEFAULT_CONFIG)
    assert settings.history_season == "2013-14"
    assert (settings.training_seasons[0], settings.training_seasons[-1]) == ("2014-15", "2018-19")
    assert settings.tuning_seasons == ["2019-20", "2020-21", "2021-22"]
    assert settings.test_seasons == ["2022-23", "2023-24", "2024-25", "2025-26"]
    assert settings.seasons == [*settings.open_seasons, *settings.test_seasons]
    assert len(settings.seasons) == 13
    assert len(settings.features) == 9
    assert (settings.bootstrap_block, settings.bootstrap_other_blocks) == (5, [3, 10])


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"history_season": "2013-15"}, "history_season must be a season"),
        ({"training_seasons": ["2014-15"]}, "at least 2 seasons, one for validation"),
        ({"tuning_seasons": []}, "tuning_seasons must be a non-empty list"),
        ({"test_seasons": ["2023-24"]}, "the seasons must follow each other"),
        ({"features": ["rest_days", "rest_days"]}, "features must not repeat"),
        ({"features": []}, "features must be a non-empty list"),
        ({"form_games": 0}, "form_games must be at least 1"),
        ({"bootstrap_other_blocks": [0]}, "bootstrap_other_blocks must be at least 1"),
        ({"absence_min_games": 11}, "absence_min_games must be at most absence_games = 10"),
    ],
)
def test_wrong_nba_settings_are_rejected(values, message):
    correct = vars(load_nba_settings(DEFAULT_CONFIG))
    with pytest.raises(ValueError, match=message):
        NbaSettings(**{**correct, **values})


def test_default_bank_settings_are_loaded():
    settings = load_bank_settings(DEFAULT_CONFIG)
    months = settings.validation_month, settings.tuning_month, settings.test_month
    assert months == ("2008-10", "2009-03", "2009-10")
    assert (settings.bootstrap_block, settings.bootstrap_other_blocks) == (5, [3, 10])
    assert settings.model_seeds == 10


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"tuning_month": "2009-13"}, "tuning_month must be a month"),
        ({"test_month": "2009"}, "test_month must be a month"),
        ({"test_month": "2009-02"}, "the periods must follow each other"),
        ({"bootstrap_other_blocks": 3}, "bootstrap_other_blocks must be a list"),
        ({"features": {"client": ["age", "age"]}}, "features.client must not repeat"),
        ({"model_seeds": 0}, "model_seeds must be at least 1"),
    ],
)
def test_wrong_bank_settings_are_rejected(values, message):
    correct = vars(load_bank_settings(DEFAULT_CONFIG))
    with pytest.raises(ValueError, match=message):
        BankSettings(**{**correct, **values})
