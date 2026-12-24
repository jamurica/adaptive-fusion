"""Experiment settings loaded from a TOML file."""

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Settings of one experiment. Invalid values are rejected when the object is created."""

    seed: int
    batch_size: int = 50
    label_delay: int = 0

    def __post_init__(self):
        for name, minimum in (("seed", 0), ("batch_size", 1), ("label_delay", 0)):
            value = getattr(self, name)
            # bool is a subclass of int in Python, so it has to be excluded explicitly.
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer, got {value!r}")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}, got {value}")


def load_config(path: str | Path) -> Config:
    """Read a TOML file and return a validated Config."""
    with open(path, "rb") as file:
        values = tomllib.load(file)

    unknown = sorted(set(values) - {field.name for field in fields(Config)})
    if unknown:
        raise ValueError(f"unknown config fields: {', '.join(unknown)}")
    if "seed" not in values:
        raise ValueError("config field 'seed' is missing")
    return Config(**values)
