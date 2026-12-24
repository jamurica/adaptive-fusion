from pathlib import Path

import pytest

from adaptive_fusion.config import Config, load_config

DEFAULT_CONFIG = Path(__file__).parents[1] / "config" / "default.toml"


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
