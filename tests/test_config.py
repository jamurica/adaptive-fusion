from pathlib import Path

import pytest

from adaptive_fusion.config import (
    Config,
    SyntheticSettings,
    load_config,
    load_synthetic_settings,
)

DEFAULT_CONFIG = Path(__file__).parents[1] / "config" / "default.toml"
SYNTHETIC = {
    "n_batches": 200,
    "change_batch": 150,
    "gradual_batches": 20,
    "data_shift": 1.5,
    "concept_strength": 0.5,
    "class_share_after": 0.2,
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
