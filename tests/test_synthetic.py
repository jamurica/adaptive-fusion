import hashlib
from dataclasses import fields, replace

import numpy as np
import pytest
from helpers import (
    MAX_STANDARD_ERRORS,
    assert_labels_match_probabilities,
    wrong_class_share,
)

from adaptive_fusion.config import Config, SyntheticSettings
from adaptive_fusion.correction import NoCorrection
from adaptive_fusion.fusion import EqualWeights
from adaptive_fusion.metrics import brier_score, excess_error
from adaptive_fusion.prequential import run
from adaptive_fusion.stream import Stream
from adaptive_fusion.synthetic import (
    SCENARIOS,
    class_share_probability,
    generate,
    new_probability,
    old_probability,
    sigmoid,
    transition,
)

SEED = 42
SMALL = SyntheticSettings(
    batch_size=50,
    n_batches=20,
    change_batch=10,
    gradual_batches=4,
    data_shift=1.5,
    concept_strength=0.5,
    partial_strength=0.3,
    class_share_after=0.2,
)
FIRST = 500  # first changed row for SMALL
# 100 000 rows before the change and 100 000 after it.
LARGE = replace(SMALL, batch_size=1000, n_batches=200, change_batch=100, gradual_batches=40)
LARGE_FIRST = 100_000

# SHA-256 of X, y and p for SMALL and SEED, written down before concept_partial was added.
FINGERPRINTS = {
    "no_drift": "af5dbe10dfaf543f",
    "unused_feature": "e49793193e8fec66",
    "data_drift": "1ffdfcd3d92748f7",
    "concept_sudden": "67dde8ab8da98666",
    "concept_gradual": "4c14afa84a5d0a0b",
    "both": "a88a666fae4d585e",
    "class_share": "4b45c85c41b57bb9",
}


@pytest.fixture(scope="module")
def large():
    return {scenario: generate(scenario, LARGE, SEED) for scenario in SCENARIOS}


def after_change(data):
    """Return the changed rows, or all rows if nothing changes."""
    return slice(data.change_row or 0, None)


def assert_means_close(first, second):
    """Check that two independent samples have the same mean."""
    standard_error = np.sqrt(first.var() / len(first) + second.var() / len(second))
    assert abs(first.mean() - second.mean()) <= MAX_STANDARD_ERRORS * standard_error


# --- Formulas ---


def test_probabilities_match_hand_calculation():
    # s_old = 1 + 0 + 1 * 1 = 2, s_new = 1 for strength 0.5 and 0 for strength 1
    x = np.array([[1.0, 0.0, 1.0, 1.0, 0.0]])
    old, new = old_probability(x)[0], new_probability(x, 0.5)[0]

    assert old == pytest.approx(0.8808, abs=5e-5)
    assert new == pytest.approx(0.7311, abs=5e-5)
    assert new_probability(x, 1.0)[0] == pytest.approx(0.5)
    assert 0.5 * old + 0.5 * new == pytest.approx(0.8059, abs=5e-5)
    # 2 + log(0.2 / 0.8) = 0.6137
    assert class_share_probability(x, 0.2)[0] == pytest.approx(0.6488, abs=5e-5)
    # Strength 0.3 leaves the factor 0.4, so s = 1 + 0 + 0.4 * 1 = 1.4.
    assert new_probability(x, 0.3)[0] == pytest.approx(0.8022, abs=5e-5)


def test_zero_strength_and_equal_share_leave_the_relation_unchanged():
    X = generate("no_drift", SMALL, SEED).X
    np.testing.assert_array_equal(new_probability(X, 0.0), old_probability(X))
    np.testing.assert_array_equal(class_share_probability(X, 0.5), old_probability(X))


def test_transition_starts_at_the_change_and_ends_at_one():
    m = transition(1000, SMALL)

    assert np.all(m[: FIRST + 1] == 0)
    assert m[FIRST + 1] == pytest.approx(1 / 200)
    assert m[FIRST + 100] == 0.5
    assert m[FIRST + 199] < 1
    assert np.all(m[FIRST + 200 :] == 1)


# --- Exact comparison with no_drift ---


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_rows_before_the_change_are_identical(scenario):
    base, data = generate("no_drift", SMALL, SEED), generate(scenario, SMALL, SEED)
    for name in ("X", "y", "p"):
        np.testing.assert_array_equal(getattr(data, name)[:FIRST], getattr(base, name)[:FIRST])


@pytest.mark.parametrize("scenario", [name for name in SCENARIOS if name != "no_drift"])
def test_something_changes_right_after_the_change(scenario):
    base, data = generate("no_drift", SMALL, SEED), generate(scenario, SMALL, SEED)
    assert data.change_row == FIRST
    # In the gradual scenario m is still 0 in the first changed row, so the next one is checked.
    row = FIRST + 1
    assert np.any(data.X[row] != base.X[row]) or data.p[row] != base.p[row]


def test_no_drift_has_no_change_row_and_uses_the_old_relation():
    data = generate("no_drift", SMALL, SEED)
    assert data.change_row is None
    np.testing.assert_array_equal(data.p, old_probability(data.X))


def test_concept_scenarios_change_only_the_relation():
    base = generate("no_drift", SMALL, SEED)
    sudden = generate("concept_sudden", SMALL, SEED)
    gradual = generate("concept_gradual", SMALL, SEED)
    old, new = old_probability(base.X), new_probability(base.X, 0.5)

    np.testing.assert_array_equal(sudden.X, base.X)
    np.testing.assert_array_equal(gradual.X, base.X)
    np.testing.assert_array_equal(sudden.p[FIRST:], new[FIRST:])

    halfway, end = FIRST + 100, FIRST + 200
    assert gradual.p[FIRST] == old[FIRST]
    assert gradual.p[halfway] == pytest.approx((old[halfway] + new[halfway]) / 2)
    np.testing.assert_array_equal(gradual.p[end:], new[end:])


def test_partial_change_keeps_the_features_and_weakens_the_product():
    base = generate("no_drift", SMALL, SEED)
    partial = generate("concept_partial", SMALL, SEED)
    x1, x2, x3, x4 = base.X[FIRST:, :4].T

    np.testing.assert_array_equal(partial.X, base.X)
    np.testing.assert_array_equal(partial.y[:FIRST], base.y[:FIRST])
    np.testing.assert_array_equal(partial.p[:FIRST], base.p[:FIRST])
    np.testing.assert_allclose(partial.p[FIRST:], sigmoid(x1 + x2 + 0.4 * x3 * x4))


def test_unused_feature_changes_only_x5():
    base, data = generate("no_drift", SMALL, SEED), generate("unused_feature", SMALL, SEED)

    np.testing.assert_array_equal(data.X[:, :4], base.X[:, :4])
    np.testing.assert_array_equal(data.p, base.p)
    np.testing.assert_array_equal(data.y, base.y)
    np.testing.assert_array_equal(data.X[FIRST:, 4], base.X[FIRST:, 4] + 1.5)


def test_data_drift_moves_x1_and_keeps_the_relation():
    base, data = generate("no_drift", SMALL, SEED), generate("data_drift", SMALL, SEED)

    np.testing.assert_array_equal(data.X[FIRST:, 0], base.X[FIRST:, 0] + 1.5)
    np.testing.assert_array_equal(data.X[:, 1:], base.X[:, 1:])
    np.testing.assert_array_equal(data.p, old_probability(data.X))


def test_both_joins_the_data_drift_with_the_sudden_concept_change():
    drift, both = generate("data_drift", SMALL, SEED), generate("both", SMALL, SEED)

    np.testing.assert_array_equal(both.X, drift.X)
    np.testing.assert_array_equal(both.p[FIRST:], new_probability(drift.X, 0.5)[FIRST:])


@pytest.mark.parametrize("scenario", FINGERPRINTS)
def test_earlier_scenarios_have_not_changed(scenario):
    data = generate(scenario, SMALL, SEED)
    # Rounding allows for a different last digit on another computer, + 0.0 turns -0.0 into 0.0.
    parts = [np.round(a.astype("<f8"), 9) + 0.0 for a in (data.X, data.y, data.p)]
    digest = hashlib.sha256(b"".join(part.tobytes() for part in parts)).hexdigest()
    assert digest.startswith(FINGERPRINTS[scenario])


# --- Statistical checks on a large sample ---


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_labels_agree_with_the_true_probability(large, scenario):
    data = large[scenario]
    # Only changed rows are used, because unchanged ones could hide an error made after the change.
    rows = after_change(data)
    assert_labels_match_probabilities(data.y[rows], data.p[rows])


def test_check_of_labels_catches_a_wrong_true_probability():
    data = wrong_class_share(LARGE, SEED)
    assert_labels_match_probabilities(data.y[:LARGE_FIRST], data.p[:LARGE_FIRST])
    with pytest.raises(AssertionError, match="labels do not match p"):
        assert_labels_match_probabilities(data.y[LARGE_FIRST:], data.p[LARGE_FIRST:])


def test_class_share_before_and_after_the_change(large):
    y = large["class_share"].y
    for labels, share in ((y[:LARGE_FIRST], 0.5), (y[LARGE_FIRST:], 0.2)):
        standard_error = np.sqrt(share * (1 - share) / len(labels))
        assert abs(labels.mean() - share) <= MAX_STANDARD_ERRORS * standard_error


@pytest.mark.parametrize("label", [0, 1])
def test_class_share_keeps_the_features_within_each_class(large, label):
    data = large["class_share"]
    in_class = data.y == label
    before = data.X[:LARGE_FIRST][in_class[:LARGE_FIRST]]
    after = data.X[LARGE_FIRST:][in_class[LARGE_FIRST:]]

    assert_means_close(before[:, 0], after[:, 0])
    assert_means_close(before[:, 1], after[:, 1])
    assert_means_close(before[:, 2] * before[:, 3], after[:, 2] * after[:, 3])


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_brier_score_splits_into_excess_error_and_label_noise(large, scenario):
    data = large[scenario]
    # This prediction ignores x3 * x4. A constant 0.5 would not test anything, because then the
    # equality holds for any labels.
    p_hat = sigmoid(data.X[:, 0] + data.X[:, 1])
    expected = excess_error(p_hat, data.p) + np.mean(data.p * (1 - data.p))

    # For fixed p the only random part of a row is 2 * (p_hat - p) * (p - y) + (p - y)^2.
    # Its variance is p * (1 - p) * (1 - 2 * p_hat)^2.
    variance = data.p * (1 - data.p) * (1 - 2 * p_hat) ** 2
    standard_error = np.sqrt(variance.sum()) / len(p_hat)

    assert excess_error(p_hat, data.p) > 0.01
    difference = brier_score(p_hat, data.y) - expected
    assert abs(difference) <= MAX_STANDARD_ERRORS * standard_error


# --- Repeatability, names and errors ---


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_seed_decides_about_the_data(scenario):
    first, second = generate(scenario, SMALL, SEED), generate(scenario, SMALL, SEED)
    other = generate(scenario, SMALL, SEED + 1)
    for name in ("X", "y", "p"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        assert not np.array_equal(getattr(first, name), getattr(other, name))


def test_names_say_which_features_are_for_the_models():
    data = generate("no_drift", SMALL, SEED)
    assert data.feature_names == ("x1", "x2", "x3", "x4", "x5")
    assert data.model_feature_names == ("x1", "x2", "x3", "x4")
    assert data.X.shape == (1000, 5)


def test_generated_arrays_are_read_only():
    data = generate("no_drift", SMALL, SEED)
    for array in (data.X, data.y, data.p):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError, match="unknown scenario 'drift', expected one of: no_drift"):
        generate("drift", SMALL, SEED)


# --- Connection with the evaluation loop ---


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_generated_data_passes_through_the_loop(scenario):
    data = generate(scenario, SMALL, SEED)
    stream = Stream(P=np.full((len(data.y), 4), 0.5), y=data.y, X=data.X)
    result = run(stream, EqualWeights(), NoCorrection(), Config(seed=SEED, batch_size=50))

    assert brier_score(result.corrected, stream.y) == pytest.approx(0.25)


def test_stream_has_no_place_for_the_true_probability():
    assert {field.name for field in fields(Stream)} == {"P", "y", "X", "batch_sizes"}
