from pathlib import Path

import numpy as np
import pytest
from helpers import make_elec2_table

from adaptive_fusion.config import load_elec2_settings
from adaptive_fusion.elec2_data import DAY, to_data
from adaptive_fusion.elec2_features import FEATURES, build_features, previous_label_forecasts
from adaptive_fusion.split import Periods

CONFIG = Path(__file__).parents[1] / "config" / "default.toml"
NAMES = list(FEATURES)
DATA = to_data(make_elec2_table(8))
N_CALENDAR = 3  # the last features come from the calendar and never react to prices or demand


def first_changed_row(build, row, label_delay):
    """Change P and Z in the given row and later. Return the first row whose features differ."""
    price, demand = DATA.price.copy(), DATA.demand.copy()
    price[row:] += 1
    demand[row:] += 1
    before = build(DATA.price, DATA.demand, NAMES, label_delay)
    after = build(price, demand, NAMES, label_delay)
    differs = ~np.all((before == after) | (np.isnan(before) & np.isnan(after)), axis=1)
    return int(np.flatnonzero(differs)[0])


def check_no_leakage(build, label_delay):
    """Features of row i may use nothing later than row i - 1 - 48k, and must use that row."""
    for row in (100, 143, 144, 145, 200):
        assert first_changed_row(build, row, label_delay) == row + 1 + DAY * label_delay


# With a delay of 2 this means: features of row i use nothing later than row i - 97.
@pytest.mark.parametrize("label_delay", [0, 2])
def test_features_do_not_know_current_or_later_prices_and_demand(label_delay):
    check_no_leakage(build_features, label_delay)


def test_leakage_check_catches_features_that_see_the_current_row():
    def one_row_too_late(price, demand, names, label_delay):
        return build_features(np.roll(price, -1), np.roll(demand, -1), names, label_delay)

    with pytest.raises(AssertionError):
        check_no_leakage(one_row_too_late, 0)


def test_leakage_check_catches_features_that_ignore_the_delay():
    with pytest.raises(AssertionError):
        check_no_leakage(lambda p, z, names, label_delay: build_features(p, z, names, 0), 2)


@pytest.mark.parametrize("label_delay", [0, 2])
def test_changing_one_price_changes_the_features_of_the_first_row_that_may_see_it(label_delay):
    row = 150
    price = DATA.price.copy()
    price[row] += 1
    before = build_features(DATA.price, DATA.demand, NAMES, label_delay)
    after = build_features(price, DATA.demand, NAMES, label_delay)
    first = row + 1 + DAY * label_delay
    np.testing.assert_array_equal(before[first - DAY : first], after[first - DAY : first])
    changed = {
        name for name, a, b in zip(NAMES, before[first], after[first], strict=True) if a != b
    }
    assert changed == {"price_lag_1", "price_mean_48", "price_std_48"}


def test_every_feature_matches_a_hand_calculation():
    # Two days. P grows by 1 in every row and Z is twice as large. Row 60 is the 12th half-hour of
    # Wednesday, 8 May 1996, and sees rows 12 to 59.
    price = np.arange(96.0)
    X = build_features(price, 2 * price, NAMES, label_delay=0)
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
    assert dict(zip(NAMES, X[60], strict=True)) == pytest.approx(expected, abs=1e-12)


def test_weekend_and_time_follow_the_row_number():
    X = build_features(DATA.price, DATA.demand, ["weekend", "time_sin"], 0)
    # Batch 0 is a Tuesday, so batches 4 and 5 are Saturday and Sunday.
    np.testing.assert_array_equal(X[::DAY, 0], [0, 0, 0, 0, 1, 1, 0, 0])
    assert X[12, 1] == pytest.approx(1)
    assert X[36, 1] == pytest.approx(-1)


@pytest.mark.parametrize("label_delay", [0, 2])
def test_only_batches_without_history_have_missing_values(label_delay):
    X = build_features(DATA.price, DATA.demand, NAMES, label_delay)
    without_history = DAY * (1 + label_delay)
    assert np.all(np.any(np.isnan(X[:without_history]), axis=1))
    assert np.all(np.isfinite(X[without_history:]))
    assert np.all(np.isfinite(X[:, -N_CALENDAR:]))


def test_configured_features_exist_and_unknown_ones_are_rejected():
    assert load_elec2_settings(CONFIG).features == NAMES
    with pytest.raises(ValueError, match="unknown features: price_now"):
        build_features(DATA.price, DATA.demand, ["price_lag_1", "price_now"], 0)


# --- Reference points ---


def test_previous_label_matches_a_hand_calculation():
    # Training: batch 1, tuning: batch 2. Only the labels below are 1.
    y = np.zeros(3 * DAY, dtype=int)
    y[[50, 51, 52, 60]] = 1
    y[[96, 97]] = 1
    result = previous_label_forecasts(y, Periods(144, DAY, 1, 2, 3, first_training_batch=1), 0)
    # In rows 48-95 four rows follow a 1 (51, 52, 53, 61), and two of them are 1.
    assert result.up_after_up == pytest.approx(2 / 4)
    # The other 44 rows follow a 0, and two of them are 1 (50 and 60).
    assert result.up_after_down == pytest.approx(2 / 44)
    # Rows 96, 97, 98 and 99 follow rows 95 (0), 96 (1), 97 (1) and 98 (0).
    np.testing.assert_array_equal(result.repeated[:4], [0, 1, 1, 0])
    assert result.probability[:4] == pytest.approx([2 / 44, 0.5, 0.5, 2 / 44])
    assert len(result.repeated) == DAY


def test_previous_label_with_late_labels_matches_a_hand_calculation():
    # The delay is 2, so row i knows the label of row i - 97. Training: batch 3, tuning: batch 4.
    y = np.zeros(5 * DAY, dtype=int)
    y[[47, 50]] = 1  # seen by rows 144 and 147, the first and the fourth row of batch 3
    y[[144, 150]] = 1
    y[95] = 1  # seen by row 192, the first row of batch 4
    result = previous_label_forecasts(y, Periods(240, DAY, 3, 4, 5, first_training_batch=3), 2)
    assert result.up_after_up == pytest.approx(1 / 2)  # of rows 144 and 147 only 144 is 1
    assert result.up_after_down == pytest.approx(1 / 46)  # row 150 among the other 46 rows
    np.testing.assert_array_equal(result.repeated[:3], [1, 0, 0])
    assert result.probability[:2] == pytest.approx([1 / 2, 1 / 46])


@pytest.mark.parametrize("label_delay", [0, 2])
def test_previous_label_uses_only_known_labels(label_delay):
    periods = Periods(8 * DAY, DAY, 4, 5, 8, first_training_batch=1 + label_delay)
    before = previous_label_forecasts(DATA.y, periods, label_delay)
    row = 6 * DAY + 5
    y = DATA.y.copy()
    y[row:] = 1 - y[row:]
    after = previous_label_forecasts(y, periods, label_delay)
    changed = np.flatnonzero(before.repeated != after.repeated) + 5 * DAY
    assert (after.up_after_up, after.up_after_down) == (before.up_after_up, before.up_after_down)
    if label_delay == 0:
        assert changed[0] == row + 1
    else:
        assert len(changed) == 0  # the labels would be known only after the end of the data
