"""The rule for choosing the settings of a method, and the settings chosen on artificial data.

Every method gets its most accurate setting. The methods to which the gate will be compared also
get their calmest setting: the one that moves the weights least and is almost as accurate.
"""

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

SYNTHETIC_DIR = Path("results/comparison")  # written by comparison_check


class Choice(NamedTuple):
    """Positions in the grid."""

    accurate: int
    calm: int


def choose(errors: Sequence[float], movements: Sequence[float], delta: float) -> Choice:
    """Choose the most accurate and the calmest setting of one method.

    The most accurate one has the smallest error. The calmest one has the least weight movement
    among settings whose error is at most delta above the smallest error. At equal movement the
    smaller error wins, and then the earlier position in the grid.
    """
    if delta < 0:
        raise ValueError(f"delta must not be negative, got {delta}")
    accurate = int(np.argmin(errors))
    allowed = [i for i, error in enumerate(errors) if error <= errors[accurate] + delta]
    calm = min(allowed, key=lambda i: (movements[i], errors[i], i))
    return Choice(accurate, calm)


@dataclass(frozen=True)
class SyntheticChoice:
    """Settings of one method chosen on artificial data, as rows of the table with all settings."""

    accurate: dict[str, str]
    calm: dict[str, str] | None  # None for a method without a calmest setting


def synthetic_choices(
    calm_methods: Sequence[str],
    step_name: str,
    equal_name: str,
    delta_share: float,
    directory: Path = SYNTHETIC_DIR,
) -> tuple[dict[str, SyntheticChoice], float]:
    """Read the tables of comparison_check and return the chosen settings and delta.

    The tables are rounded to 6 decimal places. This makes some errors equal, so the most accurate
    settings are taken from settings.csv, where they were chosen from full numbers.
    """
    tables = [_read(directory / name) for name in ("grids.csv", "settings.csv", "comparison.csv")]
    grids, chosen, main = tables
    best = {row["metoda"]: row["wybrane ustawienie"] for row in chosen}
    errors = {row["metoda"]: float(row["średni błąd"]) for row in main}
    delta = delta_share * (errors[equal_name] - errors[step_name])

    choices = {}
    for name in best:
        rows = [row for row in grids if row["metoda"] == name]
        accurate = next(row for row in rows if row["ustawienie"] == best[name])
        calm = None
        if name in calm_methods:
            values = [[float(r["średni błąd"]), float(r["ruch wag, średnio"])] for r in rows]
            calm = rows[choose(*zip(*values, strict=True), delta).calm]
        choices[name] = SyntheticChoice(accurate, calm)
    return choices, delta


def _read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing, run first: python -m adaptive_fusion.comparison_check"
        )
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))
