import csv

import pytest

from adaptive_fusion.setting_choice import choose, synthetic_choices


def test_the_calmest_setting_must_be_almost_as_accurate():
    errors, movements = [0.100, 0.101, 0.103, 0.100], [5.0, 3.0, 1.0, 4.0]
    assert choose(errors, movements, delta=0.0015) == (0, 1)
    assert choose(errors, movements, delta=0.01) == (0, 2)
    # Without any margin only equally accurate settings are left.
    assert choose(errors, movements, delta=0) == (0, 3)


def test_both_choices_may_be_the_same():
    assert choose([0.2, 0.1], [9.0, 2.0], delta=0.5) == (1, 1)


def test_an_error_exactly_delta_above_the_smallest_one_is_allowed():
    assert choose([0.5, 0.75], [2.0, 1.0], delta=0.25) == (0, 1)


def test_ties_go_to_the_smaller_error_and_then_to_the_earlier_setting():
    assert choose([0.12, 0.11, 0.10], [1.0, 1.0, 2.0], delta=0.05) == (2, 1)
    assert choose([0.10, 0.10, 0.10], [1.0, 1.0, 1.0], delta=0.05) == (0, 0)


def test_negative_delta_is_rejected():
    with pytest.raises(ValueError, match="delta must not be negative"):
        choose([0.1], [1.0], delta=-0.1)


def write(path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        csv.writer(file).writerows([header, *rows])


def test_choices_from_the_synthetic_tables(tmp_path):
    grid = ["metoda", "ustawienie", "średni błąd", "ruch wag, średnio"]
    rows = [
        ["krok", "a", "0.003", "5"],
        ["krok", "b", "0.003", "4"],
        ["krok", "c", "0.00305", "1"],
        ["krok", "d", "0.0032", "0.5"],
        ["stacking", "e", "0.006", "nan"],
    ]
    write(tmp_path / "grids.csv", grid, rows)
    # Rounding made the errors of a and b equal. Full numbers have shown that b is better.
    write(
        tmp_path / "settings.csv",
        ["metoda", "wybrane ustawienie"],
        [["krok", "b"], ["stacking", "e"]],
    )
    write(
        tmp_path / "comparison.csv",
        ["metoda", "średni błąd"],
        [["krok", "0.003"], ["równe wagi", "0.008"]],
    )

    choices, delta = synthetic_choices(["krok"], "krok", "równe wagi", 0.02, tmp_path)
    assert delta == pytest.approx(0.0001)
    assert choices["krok"].accurate["ustawienie"] == "b"
    assert choices["krok"].calm["ustawienie"] == "c"
    assert choices["stacking"].accurate["ustawienie"] == "e"
    assert choices["stacking"].calm is None


def test_missing_synthetic_tables_are_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m adaptive_fusion.comparison_check"):
        synthetic_choices([], "krok", "równe wagi", 0.02, tmp_path)
