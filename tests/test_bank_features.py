import numpy as np
import pytest
from bank_helpers import BANK, MIN_CALLS, copy_table, make_bank_table

from adaptive_fusion.bank_data import to_data
from adaptive_fusion.bank_features import build_features, feature_columns, learn_categories
from adaptive_fusion.config import load_bank_settings

COLUMNS = {
    "age": np.array([30.0, 50.0, 41.0]),
    "job": np.array(["unknown", "admin.", "student"]),
    "pdays": np.array([999.0, 3.0, 0.0]),
    "poutcome": np.array(["nonexistent", "success", "failure"]),
}


def test_features_by_hand():
    names = ["age", "job", "pdays_known", "poutcome"]
    categories = learn_categories(COLUMNS, names, slice(0, 2))
    assert feature_columns(names, categories) == [
        "age",
        "job=admin.",
        "job=unknown",
        "pdays_known",
        "poutcome=nonexistent",
        "poutcome=success",
    ]
    # Row 2 has a job and a result that the first two rows do not know, so it gets only zeros there.
    expected = [[30, 0, 1, 0, 1, 0], [50, 1, 0, 1, 0, 1], [41, 0, 0, 1, 0, 0]]
    np.testing.assert_array_equal(build_features(COLUMNS, names, categories), expected)


def test_unknown_features_are_rejected():
    for name in ("duration", "month", "y", "pdays"):
        with pytest.raises(ValueError, match=f"unknown features: {name}"):
            learn_categories(COLUMNS, ["age", name], slice(None))


def test_duration_and_month_change_no_feature():
    table = make_bank_table()
    data = to_data(table, BANK, MIN_CALLS)
    changed = copy_table(table)
    changed["duration"][:] = "7"
    # The month is changed after the dates were rebuilt from it.
    again = to_data(changed, BANK, MIN_CALLS)
    again.month[:] = "2008-05"
    for names in BANK.features.values():
        first, second = (
            build_features(d.columns, names, learn_categories(d.columns, names, slice(0, 300)))
            for d in (data, again)
        )
        np.testing.assert_array_equal(first, second)


def test_the_two_versions_differ_only_by_the_indicators():
    features = load_bank_settings("config/default.toml").features
    assert list(features) == ["client", "economy"]
    indicators = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
    assert features["economy"] == [*features["client"], *indicators]
    assert len(features["client"]) == 13
