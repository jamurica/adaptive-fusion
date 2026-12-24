"""Experiment settings loaded from a TOML file."""

import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

SYNTHETIC_SECTION = "synthetic"


def _check_integer(name: str, value, minimum: int) -> None:
    """Raise ValueError unless value is an integer not smaller than minimum."""
    # bool is a subclass of int in Python, so it has to be excluded explicitly.
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def _check_number(name: str, value) -> None:
    """Raise ValueError unless value is a finite number."""
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


@dataclass(frozen=True)
class Config:
    """Settings of one experiment. Invalid values are rejected when the object is created."""

    seed: int
    batch_size: int = 50
    label_delay: int = 0

    def __post_init__(self):
        for name, minimum in (("seed", 0), ("batch_size", 1), ("label_delay", 0)):
            _check_integer(name, getattr(self, name), minimum)


@dataclass(frozen=True)
class SyntheticSettings:
    """Settings of the artificial data. Impossible values are rejected."""

    batch_size: int
    n_batches: int
    change_batch: int  # first changed batch, counted from 0
    gradual_batches: int  # length of the transition in the gradual scenario
    data_shift: float  # how far the mean of a feature moves
    concept_strength: float  # 0: relation unchanged, 0.5: no product x3 * x4, 1: reversed sign
    class_share_after: float  # P(Y=1) after the change in the class share scenario

    def __post_init__(self):
        _check_integer("batch_size", self.batch_size, 1)
        _check_integer("n_batches", self.n_batches, 2)
        _check_integer("change_batch", self.change_batch, 1)
        _check_integer("gradual_batches", self.gradual_batches, 1)
        for name in ("data_shift", "concept_strength", "class_share_after"):
            _check_number(name, getattr(self, name))

        if self.change_batch > self.n_batches - 1:
            raise ValueError(
                f"change_batch must be between 1 and n_batches - 1 = {self.n_batches - 1}, "
                f"got {self.change_batch}"
            )
        if self.change_batch + self.gradual_batches > self.n_batches:
            raise ValueError(
                f"gradual_batches runs past the end of the data: {self.change_batch} + "
                f"{self.gradual_batches} is more than n_batches = {self.n_batches}"
            )
        if not 0 <= self.concept_strength <= 1:
            raise ValueError(f"concept_strength must lie in [0, 1], got {self.concept_strength}")
        if not 0 < self.class_share_after < 1:
            raise ValueError(
                f"class_share_after must lie strictly between 0 and 1, got {self.class_share_after}"
            )


def _read_toml(path: str | Path) -> dict:
    with open(path, "rb") as file:
        return tomllib.load(file)


def _check_unknown(values: dict, allowed: set[str], where: str) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"unknown {where} fields: {', '.join(unknown)}")


def load_config(path: str | Path) -> Config:
    """Read a TOML file and return a validated Config. The [synthetic] section is left out."""
    values = _read_toml(path)
    values.pop(SYNTHETIC_SECTION, None)

    _check_unknown(values, {field.name for field in fields(Config)}, "config")
    if "seed" not in values:
        raise ValueError("config field 'seed' is missing")
    return Config(**values)


def load_synthetic_settings(path: str | Path) -> SyntheticSettings:
    """Read the [synthetic] section. The batch size comes from the main part of the same file."""
    batch_size = load_config(path).batch_size
    values = _read_toml(path).get(SYNTHETIC_SECTION)
    if not isinstance(values, dict):
        raise ValueError(f"config section [{SYNTHETIC_SECTION}] is missing")

    expected = {field.name for field in fields(SyntheticSettings)} - {"batch_size"}
    _check_unknown(values, expected, f"[{SYNTHETIC_SECTION}]")
    missing = sorted(expected - set(values))
    if missing:
        raise ValueError(f"missing [{SYNTHETIC_SECTION}] fields: {', '.join(missing)}")
    return SyntheticSettings(batch_size=batch_size, **values)
