from datetime import date
from pathlib import Path

import numpy as np
import pytest
from helpers import make_elec2_table, write_elec2

from adaptive_fusion import elec2_data
from adaptive_fusion.config import load_elec2_settings, load_split_settings
from adaptive_fusion.elec2_data import (
    COLUMNS,
    DATA_PATH,
    DAY,
    N_BATCHES,
    IntegrityError,
    batch_date,
    check_integrity,
    elec2_periods,
    load_elec2,
    read_table,
)

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "config" / "default.toml"
SETTINGS, SPLIT = load_elec2_settings(CONFIG), load_split_settings(CONFIG)
N_LOADED = 566 * DAY


@pytest.fixture(scope="module")
def full_table():
    """Artificial data as long as the real file."""
    return make_elec2_table(N_BATCHES)


def changed(table, column, row, value):
    values = table[column].copy()
    values[row] = value
    return {**table, column: values}


def check(table):
    """Check with the class share of the artificial data, which differs from the real one."""
    check_integrity(table, up_share=np.mean(table["class"] == "UP"))


# --- Calendar and periods ---


def test_calendar_repeats_one_day_and_ends_on_the_right_date():
    assert batch_date(0) == date(1996, 5, 7)
    assert batch_date(0).weekday() == 1  # Tuesday
    assert batch_date(361) == date(1997, 5, 3)
    assert batch_date(362) == batch_date(363) == date(1997, 5, 4)
    assert batch_date(364) == date(1997, 5, 5)
    assert batch_date(943) == date(1998, 12, 5)


def test_periods_have_377_189_and_378_batches_in_order_without_overlap():
    periods = elec2_periods(SETTINGS, SPLIT, label_delay=0, n_batches=N_BATCHES)
    batches = np.arange(N_BATCHES * DAY) // DAY
    training, tuning, test = (
        np.unique(batches[part]) for part in (periods.training, periods.tuning, periods.test)
    )
    # Batch 0 belongs to the training period, but it has no complete features.
    np.testing.assert_array_equal(training, np.arange(1, 377))
    np.testing.assert_array_equal(tuning, np.arange(377, 566))
    np.testing.assert_array_equal(test, np.arange(566, 944))
    assert (periods.tuning_batch, len(tuning), len(test)) == (377, 189, 378)
    np.testing.assert_array_equal(np.unique(batches[periods.fitting]), np.arange(1, 283))
    np.testing.assert_array_equal(np.unique(batches[periods.validation]), np.arange(283, 377))


def test_batches_without_history_are_left_out_of_training_when_labels_are_late():
    periods = elec2_periods(SETTINGS, SPLIT, label_delay=2, n_batches=566)
    # At the end the labels of batches 375 and 376 are not revealed before batch 377 is predicted.
    assert periods.training == slice(3 * DAY, 375 * DAY)
    assert periods.validation == slice(283 * DAY, 375 * DAY)
    assert periods.after_training.start == 377 * DAY
    assert periods.test == slice(N_LOADED, N_LOADED)  # empty


# --- Integrity checks ---


def test_correct_table_passes(full_table):
    check(full_table)


def test_swapped_label_is_caught(full_table):
    row = 30_000
    other = "DOWN" if full_table["class"][row] == "UP" else "UP"
    table = changed(full_table, "class", row, other)
    with pytest.raises(IntegrityError, match=r"in 1 rows:\n  row 30000: price"):
        check(table)


def test_missing_row_is_caught(full_table):
    table = {name: np.delete(values, 20_000) for name, values in full_table.items()}
    with pytest.raises(IntegrityError, match="expected 45312 rows, got 45311"):
        check(table)


def test_missing_value_is_caught_also_after_reading_the_file(full_table, tmp_path):
    table = changed(full_table, "nswdemand", 123, np.nan)
    with pytest.raises(IntegrityError, match=r"column nswdemand: 1 rows, first \[123\]"):
        check(read_table(write_elec2(table, tmp_path / "elec2.csv")))


@pytest.mark.parametrize(
    ("column", "row", "value", "message"),
    [
        ("class", 5, "", "neither UP nor DOWN"),
        ("day", 100, 7.5, "day of the week changes inside a batch"),
        ("day", slice(400 * DAY, 401 * DAY), 0.0, r"unexpected day of the week in batches \[400\]"),
        ("period", 100, 0.0, "not in the same order"),
        ("date", 100, 0.5, "date changes inside a batch"),
        ("date", slice(363 * DAY, 364 * DAY), 0.3625, "only batch 363 should repeat"),
        ("date", slice(500 * DAY, 501 * DAY), 0.498, r"got batches \[363, 500\]"),
    ],
)
def test_other_faults_are_caught(full_table, column, row, value, message):
    with pytest.raises(IntegrityError, match=message):
        check(changed(full_table, column, row, value))


def test_wrong_class_share_is_caught(full_table):
    with pytest.raises(IntegrityError, match="expected a share of UP of 0.9"):
        check_integrity(full_table, up_share=0.9)


def test_wrong_columns_are_caught(full_table, tmp_path):
    table = {("price" if n == "nswprice" else n): v[:10] for n, v in full_table.items()}
    with pytest.raises(IntegrityError, match="expected columns date, day, period, nswprice"):
        read_table(write_elec2(table, tmp_path / "elec2.csv"))


# --- Loader ---


def test_test_period_is_returned_only_on_request(full_table, tmp_path):
    path = write_elec2(full_table, tmp_path / "elec2.csv")
    data = load_elec2(path, SETTINGS)
    for values, name in ((data.price, "nswprice"), (data.demand, "nswdemand")):
        np.testing.assert_array_equal(values, full_table[name][:N_LOADED])
    np.testing.assert_array_equal(data.y, full_table["class"][:N_LOADED] == "UP")
    assert len(load_elec2(path, SETTINGS, include_test=True).y) == N_BATCHES * DAY


def test_too_short_file_is_rejected(full_table, tmp_path):
    table = {name: values[:1000] for name, values in full_table.items()}
    with pytest.raises(IntegrityError, match="expected at least 27168 rows, got 1000"):
        load_elec2(write_elec2(table, tmp_path / "elec2.csv"), SETTINGS)


# --- Download ---


def test_failed_download_explains_how_to_get_the_file(monkeypatch, tmp_path):
    def no_connection(**arguments):
        raise OSError("no connection")

    monkeypatch.setattr(elec2_data, "fetch_openml", no_connection)
    path = tmp_path / "elec2.csv"
    with pytest.raises(SystemExit, match=r"(?s)https://www.openml.org/d/151.*no connection"):
        elec2_data.main(path)
    assert not path.exists()


def test_existing_file_is_not_downloaded_again(monkeypatch, tmp_path, capsys):
    path = write_elec2(make_elec2_table(3), tmp_path / "elec2.csv")
    monkeypatch.setattr(elec2_data, "fetch_openml", lambda **arguments: pytest.fail("download"))
    with pytest.raises(SystemExit, match="NIE przeszła: expected 45312 rows"):
        elec2_data.main(path)
    assert elec2_data.checksum(path) in capsys.readouterr().out


@pytest.mark.skipif(not (ROOT / DATA_PATH).exists(), reason="data/elec2.csv is not downloaded")
def test_real_file_passes_the_integrity_checks():
    table = read_table(ROOT / DATA_PATH)
    assert tuple(table) == COLUMNS
    check_integrity(table)
