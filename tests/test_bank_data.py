from pathlib import Path

import numpy as np
import pytest
from bank_helpers import BANK, MIN_CALLS, copy_table, make_bank_table, part_rows, write_bank

from adaptive_fusion import bank_data
from adaptive_fusion.bank_data import (
    DATA_PATH,
    PART_ROWS,
    PARTS,
    TUNING,
    IntegrityError,
    bank_periods,
    check_integrity,
    day_numbers,
    identical_rows,
    load_bank,
    months_with_years,
    read_table,
    to_data,
)
from adaptive_fusion.config import load_bank_settings

ROOT = Path(__file__).parents[1]
TABLE = make_bank_table()


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    return write_bank(TABLE, tmp_path_factory.mktemp("bank") / "bank.csv")


@pytest.fixture(scope="module")
def data(path):
    return load_bank(path, BANK, MIN_CALLS)


# --- Calendar ---


def test_years_grow_when_the_month_falls_also_with_absent_months():
    names = ["may", "aug", "aug", "oct", "dec", "mar", "mar", "nov", "mar"]
    expected = ["2008-05", "2008-08", "2008-08", "2008-10", "2008-12"]
    expected += ["2009-03", "2009-03", "2009-11", "2010-03"]
    assert list(months_with_years(names)) == expected


def test_days_change_with_the_month_or_the_weekday():
    # The last Monday of December and the first one of March are different days. The two Mondays in
    # rows 5 and 6 may be a week apart, but with nothing between them they look like one day.
    month = np.array(["2008-12"] * 4 + ["2009-03"] * 4)
    weekday = np.array(["fri", "fri", "mon", "mon", "mon", "mon", "mon", "tue"])
    assert day_numbers(month, weekday).tolist() == [0, 0, 1, 1, 2, 2, 2, 3]


# --- Batches and periods ---


def test_batches_by_hand():
    # Numbers of calls on the days of July, August, October and March.
    days = [("jul", (8, 5, 12)), ("aug", (3,)), ("oct", (20, 1)), ("mar", (6, 6, 7))]
    month = [name for name, sizes in days for size in sizes for _ in range(size)]
    weekday = [
        ("mon", "tue", "wed")[i] for _, sizes in days for i, n in enumerate(sizes) for _ in range(n)
    ]
    table = {name: np.full(len(month), "1") for name in TABLE}
    table |= {"month": np.array(month), "day_of_week": np.array(weekday)}
    data = to_data(table, BANK, 12)
    # July: 8 + 5 calls, then 12. The 3 calls of August are too few, and October belongs to another
    # part, so they join the batch before. So do the single call and the last 7 calls.
    assert np.bincount(data.batch).tolist() == [13, 15, 21, 19]


def test_batches_are_whole_days_of_one_part_in_the_order_of_the_file(data):
    assert np.all(np.diff(data.batch) >= 0) and np.all(np.diff(data.day) >= 0)
    assert np.bincount(data.batch).min() >= MIN_CALLS
    for values in (data.day, data.part):
        pairs = set(zip(values.tolist(), data.batch.tolist(), strict=True))
        # Every day lies in one batch, and every batch in one part.
        smaller = values if values is data.day else data.batch
        assert len(pairs) == len(set(smaller.tolist()))
    np.testing.assert_array_equal(data.columns["age"], TABLE["age"][: len(data.y)].astype(float))
    np.testing.assert_array_equal(data.y, TABLE["y"][: len(data.y)] == "yes")


def test_periods_follow_the_calendar(data):
    periods = bank_periods(data, BANK, 0, MIN_CALLS)

    def months(rows):
        return data.month[rows][0], data.month[rows][-1]

    assert months(periods.fitting) == ("2008-05", "2008-08")
    assert months(periods.validation) == ("2008-10", "2008-12")
    assert months(periods.training) == ("2008-05", "2008-12")
    assert months(periods.after_training) == months(periods.tuning) == ("2009-03", "2009-09")
    late = bank_periods(data, BANK, 2, MIN_CALLS)
    assert late.training.stop == data.batch_starts[late.tuning_batch - 2]
    assert late.after_training == periods.after_training


# --- Loader ---


def test_the_loader_returns_the_test_period_only_when_asked(path, data):
    assert data.month[-1] == "2009-09" and data.part[-1] == TUNING
    everything = load_bank(path, BANK, MIN_CALLS, include_test=True)
    assert everything.month[-1] == "2010-11"
    np.testing.assert_array_equal(everything.batch[: len(data.y)], data.batch)
    with pytest.raises(ValueError, match="must end with the tuning period, before 2009-10"):
        bank_periods(everything, BANK, 0, MIN_CALLS)


def test_columns_that_are_never_features_are_dropped(data):
    assert not {"duration", "month", "y"} & set(data.columns)


# --- Integrity checks ---


def test_the_correct_table_passes(path):
    table = read_table(path)
    assert {name: values.tolist() for name, values in table.items()} == {
        name: values.tolist() for name, values in TABLE.items()
    }
    check_integrity(table, BANK, part_rows(TABLE))


def test_a_missing_column_is_caught(tmp_path):
    table = {name: values for name, values in TABLE.items() if name != "euribor3m"}
    with pytest.raises(IntegrityError, match="missing columns: euribor3m"):
        read_table(write_bank(table, tmp_path / "bank.csv"))
    with pytest.raises(IntegrityError, match="missing columns: euribor3m"):
        check_integrity(table, BANK, part_rows(TABLE))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("y", "maybe", r"the label is neither yes nor no: 1 rows, first \[30\]"),
        ("job", "", r"empty cells in column job: 1 rows, first \[30\]"),
        ("euribor3m", " ", "empty cells in column euribor3m"),
        ("euribor3m", "abc", "no number in column euribor3m"),
        ("age", "nan", "no number in column age"),
        ("month", "maj", "unknown name of a month"),
        ("day_of_week", "sun", "unknown name of a day of the week"),
        # June fits after May, so the first wrong row is the next one, which is May again.
        ("month", "jun", "the months are not in the expected order, first at row 31"),
    ],
)
def test_wrong_values_are_caught(column, value, message):
    table = copy_table(TABLE)
    table[column][30] = value
    with pytest.raises(IntegrityError, match=message):
        check_integrity(table, BANK, part_rows(TABLE))


def test_wrong_numbers_of_rows_are_caught():
    expected = part_rows(TABLE)
    shorter = {name: values[:-1] for name, values in TABLE.items()}
    with pytest.raises(IntegrityError, match=f"expected {sum(expected.values())} rows"):
        check_integrity(shorter, BANK, expected)
    moved = {**expected, "tuning": expected["tuning"] - 1, "test": expected["test"] + 1}
    with pytest.raises(IntegrityError, match="expected these numbers of rows"):
        check_integrity(TABLE, BANK, moved)


def test_a_row_with_a_wrong_number_of_values_is_caught(tmp_path, path):
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[5] += ";1"
    broken = tmp_path / "bank.csv"
    broken.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(IntegrityError, match="wrong number of values in row 4"):
        read_table(broken)


def test_identical_rows_are_counted():
    table = {name: np.array(["a", "b", "a", "a"]) for name in TABLE}
    assert identical_rows(table) == 2


def test_the_report_says_nothing_about_answers_of_the_test_period():
    changed = copy_table(TABLE)
    in_test = np.arange(len(changed["y"])) >= len(changed["y"]) - part_rows(TABLE)["test"]
    changed["y"][in_test] = "yes"
    # The number of identical rows is counted in the whole file, so the first line may differ.
    before, after = (
        bank_data.report(table, BANK, MIN_CALLS).splitlines()[1:] for table in (TABLE, changed)
    )
    assert before == after
    assert any(line.startswith("  2009-09") for line in before)
    assert not any("2009-10" in line for line in before)
    assert len([line for line in before if "paczek" in line]) == len(PARTS)


@pytest.mark.skipif(not (ROOT / DATA_PATH).exists(), reason="the file is not downloaded")
def test_the_real_file_passes_the_integrity_checks():
    settings = load_bank_settings(ROOT / "config" / "default.toml")
    table = read_table(ROOT / DATA_PATH)
    check_integrity(table, settings)
    data = to_data(table, settings, 50)
    batches = {part: len(np.unique(data.batch[data.part == part])) for part in PART_ROWS}
    assert batches == {"fitting": 75, "validation": 7, "tuning": 60, "test": 51}
