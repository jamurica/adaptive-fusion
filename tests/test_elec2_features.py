from pathlib import Path

import numpy as np
import pytest
from helpers import make_elec2_table

from adaptive_fusion.config import load_elec2_settings
from adaptive_fusion.elec2_data import DAY, to_data
from adaptive_fusion.elec2_features import FEATURES, build_features, previous_label_forecasts
from adaptive_fusion.split import Periods

CONFIG = Path(__file__).parents[1] / "config" / "default.toml"
SETTINGS = load_elec2_settings(CONFIG)
RELATIVE, LEVELS = SETTINGS.features["relative"], SETTINGS.features["levels"]
DATA = to_data(make_elec2_table(8))
SERIES = {"price": DATA.price, "demand": DATA.demand, "y": DATA.y}
N_CALENDAR = 3  # the last features come from the calendar and never react to the data

versions = pytest.mark.parametrize("names", [RELATIVE, LEVELS], ids=["relative", "levels"])
delays = pytest.mark.parametrize("label_delay", [0, 2])


def features(names, label_delay=0, price_constant=0.0001, **changed):
    """Build the features from the artificial data, with some of the series replaced."""
    return build_features(**{**SERIES, **changed}, **settings(names, label_delay, price_constant))


def settings(names, label_delay=0, price_constant=0.0001):
    return {"names": names, "label_delay": label_delay, "price_constant": price_constant}


def changed_from(series, row, end=None):
    """Return one series with other values in the rows from row to end."""
    values = SERIES[series].copy()
    # Not a constant shift: relative features would not see it if it covered the whole window.
    values[row:end] = 1 - values[row:end] if series == "y" else 3 * values[row:end] + 1
    return {series: values}


def first_changed_row(names, label_delay, changed, build=build_features):
    """Return the first row whose features react to the changed series, or None."""
    arguments = settings(names, label_delay)
    before, after = build(**SERIES, **arguments), build(**{**SERIES, **changed}, **arguments)
    differs = ~np.all((before == after) | (np.isnan(before) & np.isnan(after)), axis=1)
    return int(np.flatnonzero(differs)[0]) if np.any(differs) else None


def check_no_leakage(names, series, label_delay, build=build_features):
    """Features of row i may use nothing later than row i - 1 - 48k, and must use that row."""
    for row in (100, 143, 144, 145, 200):
        first = first_changed_row(names, label_delay, changed_from(series, row), build)
        assert first == row + 1 + DAY * label_delay, f"{series} changed from row {row}"


# With a delay of 2 this means: features of row i use nothing later than row i - 97.
@delays
@pytest.mark.parametrize(
    ("names", "series"),
    [
        (RELATIVE, "price"),
        (RELATIVE, "demand"),
        (RELATIVE, "y"),
        (LEVELS, "price"),
        (LEVELS, "demand"),
    ],
    ids=["relative-price", "relative-demand", "relative-y", "levels-price", "levels-demand"],
)
def test_features_do_not_know_current_or_later_values(names, series, label_delay):
    check_no_leakage(names, series, label_delay)


def test_levels_do_not_use_labels():
    assert first_changed_row(LEVELS, 0, changed_from("y", 0)) is None


@pytest.mark.parametrize("series", ["price", "demand", "y"])
def test_leakage_check_catches_features_that_see_the_current_row(series):
    def one_row_too_late(price, demand, y, **arguments):
        return build_features(np.roll(price, -1), np.roll(demand, -1), np.roll(y, -1), **arguments)

    with pytest.raises(AssertionError, match="changed from row 100"):
        check_no_leakage(RELATIVE, series, 0, one_row_too_late)


@pytest.mark.parametrize("series", ["price", "demand", "y"])
def test_leakage_check_catches_features_that_ignore_the_delay(series):
    def without_delay(label_delay, **arguments):
        return build_features(label_delay=0, **arguments)

    with pytest.raises(AssertionError, match="changed from row 100"):
        check_no_leakage(RELATIVE, series, 2, without_delay)


@delays
@pytest.mark.parametrize(
    ("names", "series", "expected"),
    [
        (LEVELS, "price", {"price_lag_1", "price_mean_48", "price_std_48"}),
        (RELATIVE, "price", {"price_relative_1", "price_relative_2", "price_relative_48"}),
        (RELATIVE, "demand", {"demand_relative_1", "demand_relative_48"}),
        (RELATIVE, "y", {"previous_label"}),
    ],
)
def test_changing_one_row_changes_the_features_of_the_first_row_that_may_see_it(
    names, series, expected, label_delay
):
    row = 150
    before = features(names, label_delay)
    after = features(names, label_delay, **changed_from(series, row, row + 1))
    first = row + 1 + DAY * label_delay
    np.testing.assert_array_equal(before[first - DAY : first], after[first - DAY : first])
    changed = {
        name for name, a, b in zip(names, before[first], after[first], strict=True) if a != b
    }
    assert changed == expected


def test_every_relative_feature_matches_a_hand_calculation():
    # Row 108 is the 12th half-hour of Thursday, 9 May 1996, and sees rows 60 to 107. Half of these
    # prices are 0.10 and half are 0.14, so their mean is 0.12 and their deviation 0.02. For the
    # demand, 0.3 and 0.5 give 0.4 and 0.1.
    # The other rows hold large values, which would be noticed at once.
    price, demand, y = np.arange(9.0, 153), np.arange(9.0, 153), np.zeros(144)
    price[60:108] = np.tile([0.10, 0.14], 24)
    demand[60:108] = np.tile([0.5, 0.3], 24)
    y[107] = 1
    X = build_features(price, demand, y, RELATIVE, 0, 0.0001)
    expected = {
        "price_relative_1": 0.02 / 0.0201,  # 0.14 in row 107
        "price_relative_2": -0.02 / 0.0201,  # 0.10 in row 106
        "price_relative_48": -0.02 / 0.0201,  # 0.10 in row 60
        "demand_relative_1": -1,  # 0.3 in row 107
        "demand_relative_48": 1,  # 0.5 in row 60
        "previous_label": 1,
        "time_sin": 1,  # a quarter of the day
        "time_cos": 0,
        "weekend": 0,
    }
    assert dict(zip(RELATIVE, X[108], strict=True)) == pytest.approx(expected, abs=1e-12)


def test_every_level_matches_a_hand_calculation():
    # Two days. P grows by 1 in every row and Z is twice as large. Row 60 is the 12th half-hour of
    # Wednesday, 8 May 1996, and sees rows 12 to 59.
    price = np.arange(96.0)
    X = build_features(price, 2 * price, np.zeros(96), **settings(LEVELS))
    expected = {
        "price_lag_1": 59,
        "price_lag_2": 58,
        "price_lag_48": 12,
        "price_mean_48": 35.5,  # (12 + 59) / 2
        # The variance of 48 consecutive whole numbers is (48^2 - 1) / 12.
        "price_std_48": np.sqrt(2303 / 12),
        "demand_lag_1": 118,
        "demand_lag_48": 24,
        "demand_mean_48": 71,
        "time_sin": 1,  # a quarter of the day
        "time_cos": 0,
        "weekend": 0,
    }
    assert dict(zip(LEVELS, X[60], strict=True)) == pytest.approx(expected, abs=1e-12)


def test_doubled_prices_change_nothing_without_the_constant():
    # Doubling only changes the exponent of a number in the computer, so the results are identical.
    doubled = 2 * DATA.price
    np.testing.assert_array_equal(
        features(RELATIVE, price_constant=0), features(RELATIVE, price_constant=0, price=doubled)
    )
    # With the constant there is a small difference, so the comparison above is not empty.
    prices = [features(RELATIVE, price=p)[DAY:, 0] for p in (DATA.price, doubled)]
    assert not np.array_equal(*prices)
    np.testing.assert_allclose(*prices, rtol=0.02)


def test_demand_without_any_change_stops_the_calculation():
    demand = DATA.demand.copy()
    demand[60:108] = 0.1
    with pytest.raises(ValueError, match="demand did not change .* for 1 rows, first row 108"):
        features(RELATIVE, demand=demand)
    assert np.all(np.isfinite(features(LEVELS, demand=demand)[DAY:]))


def test_weekend_and_time_follow_the_row_number():
    X = features(["weekend", "time_sin"])
    # Batch 0 is a Tuesday, so batches 4 and 5 are Saturday and Sunday.
    np.testing.assert_array_equal(X[::DAY, 0], [0, 0, 0, 0, 1, 1, 0, 0])
    assert X[12, 1] == pytest.approx(1)
    assert X[36, 1] == pytest.approx(-1)


@versions
@delays
def test_only_batches_without_history_have_missing_values(names, label_delay):
    X = features(names, label_delay)
    without_history = DAY * (1 + label_delay)
    assert np.all(np.any(np.isnan(X[:without_history]), axis=1))
    assert np.all(np.isfinite(X[without_history:]))
    assert np.all(np.isfinite(X[:, -N_CALENDAR:]))


def test_configured_features_exist_and_unknown_ones_are_rejected():
    assert list(SETTINGS.features) == ["relative", "levels"]  # the main version comes first
    assert set(RELATIVE) | set(LEVELS) == set(FEATURES)
    with pytest.raises(ValueError, match="unknown features: price_now"):
        features(["price_lag_1", "price_now"])


# --- Reference points ---


def test_previous_label_matches_a_hand_calculation():
    # Training: batch 1, tuning: batch 2. Only the labels below are 1.
    y = np.zeros(3 * DAY, dtype=int)
    y[[50, 51, 52, 60]] = 1
    y[[96, 97]] = 1
    result = previous_label_forecasts(y, Periods(144, DAY, 1, 2, 3, first_training_batch=1))
    # In rows 48-95 four rows follow a 1 (51, 52, 53, 61), and two of them are 1.
    assert result.up_after_up == pytest.approx(2 / 4)
    # The other 44 rows follow a 0, and two of them are 1 (50 and 60).
    assert result.up_after_down == pytest.approx(2 / 44)
    # Rows 96, 97, 98 and 99 follow rows 95 (0), 96 (1), 97 (1) and 98 (0).
    np.testing.assert_array_equal(result.repeated[:4], [0, 1, 1, 0])
    assert result.probability[:4] == pytest.approx([2 / 44, 0.5, 0.5, 2 / 44])
    assert len(result.repeated) == DAY


def test_previous_label_with_late_labels_matches_a_hand_calculation():
    # The delay is 2, so row i knows the label of row i - 97. Training: batches 3-5, but the labels
    # of batches 4 and 5 are not known yet when batch 6, the only tuning batch, is predicted.
    y = np.zeros(7 * DAY, dtype=int)
    y[[47, 50]] = 1  # seen by rows 144 and 147, the first and the fourth row of batch 3
    y[[144, 150]] = 1
    y[191] = 1  # the last row of batch 3, seen by row 288, the first row of batch 6
    y[200:280] = 1  # not revealed yet, so it must not change the shares
    periods = Periods(336, DAY, 3, 6, 7, first_training_batch=3, label_delay=2)
    result = previous_label_forecasts(y, periods)
    assert result.up_after_up == pytest.approx(1 / 2)  # of rows 144 and 147 only 144 is 1
    assert result.up_after_down == pytest.approx(2 / 46)  # rows 150 and 191 of the other 46
    np.testing.assert_array_equal(result.repeated[:3], [1, 0, 0])
    assert result.probability[:2] == pytest.approx([1 / 2, 2 / 46])


@pytest.mark.parametrize("label_delay", [0, 2])
def test_previous_label_uses_only_known_labels(label_delay):
    # Tuning starts at batch 6, when the labels are known up to batch 5 - label_delay.
    periods = Periods(8 * DAY, DAY, 1, 6, 8, 1 + label_delay, label_delay)
    before = previous_label_forecasts(DATA.y, periods)
    row = (6 - label_delay) * DAY + 5
    y = DATA.y.copy()
    y[row:] = 1 - y[row:]
    after = previous_label_forecasts(y, periods)
    changed = np.flatnonzero(before.repeated != after.repeated) + 6 * DAY
    assert (after.up_after_up, after.up_after_down) == (before.up_after_up, before.up_after_down)
    assert changed[0] == row + 1 + DAY * label_delay
