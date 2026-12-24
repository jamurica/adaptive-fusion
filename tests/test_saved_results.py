"""Compare the saved tables with copies made before the features and the grids were extended.

The tables are not in the repository, so without them these tests are skipped. They compare full
runs, which take many minutes, with the same precision as in the files: 6 decimal places.
"""

import csv
from pathlib import Path

import pytest

RESULTS = Path(__file__).parents[1] / "results"

# Old table, new table, number of columns that name a row.
TABLES = {
    "synthetic data, all methods": ("comparison_grid_12/grids.csv", "comparison/grids.csv", 2),
    "synthetic data, constant step": ("fusion_grid_12/grid.csv", "fusion/grid.csv", 3),
    "Elec2 levels, all methods": ("elec2_p8a/all_settings.csv", "elec2/levels/all_settings.csv", 2),
    "Elec2 levels, base models": ("elec2_p8a/base_models.csv", "elec2/levels/base_models.csv", 1),
    "Elec2 levels, model settings": (
        "elec2_p8a/base_model_settings.csv",
        "elec2/levels/base_model_settings.csv",
        2,
    ),
}
# The chosen setting may change with the grid, but the numbers of a setting may not.
CHOICES = {"najdokładniejsze", "najspokojniejsze", "wybrane"}


def read_rows(path, n_names):
    """Return the numbers of every row, as texts, under the names of the row."""
    with open(path, encoding="utf-8-sig", newline="") as file:
        header, *rows = csv.reader(file)
    kept = [i for i in range(n_names, len(header)) if header[i] not in CHOICES]
    return {tuple(row[:n_names]): {header[i]: row[i] for i in kept} for row in rows}


@pytest.mark.parametrize("name", TABLES)
def test_old_settings_give_the_same_numbers_as_before(name):
    *files, n_names = TABLES[name]
    old, new = (RESULTS / file for file in files)
    if not (old.exists() and new.exists()):
        pytest.skip("the saved tables are not here")
    before, after = read_rows(old, n_names), read_rows(new, n_names)
    assert before
    assert set(before) <= set(after)
    for row, numbers in before.items():
        assert {column: after[row][column] for column in numbers} == numbers, row
