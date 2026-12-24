from pathlib import Path

import numpy as np
import pytest

from adaptive_fusion.config import load_fusion_settings
from adaptive_fusion.correction import NoCorrection, PlattCorrection, fit_platt, revealed_data
from adaptive_fusion.history import History

DEFAULT_CONFIG = Path(__file__).parents[1] / "config" / "default.toml"


def make_history(P, y, batch_size=50):
    """Return a history of revealed batches. Only P and the labels matter here."""
    history = History()
    for index, start in enumerate(range(0, len(y), batch_size)):
        rows = slice(start, start + batch_size)
        values = np.full(len(y[rows]), 0.5)
        weights = np.full(P.shape[1], 1 / P.shape[1])
        history.add(values[:, None], P[rows], weights, values, values)
        history.reveal(index, y[rows])
    return history


def logit(q):
    return np.log(q / (1 - q))


def test_no_correction_keeps_probabilities_and_has_slope_one():
    p = np.array([0.0, 0.3, 1.0])
    correction = NoCorrection()
    correction.start()

    for _ in range(2):  # refitting must not change anything
        np.testing.assert_array_equal(correction.apply(p), p)
        np.testing.assert_array_equal(correction.derivative(p), [1.0, 1.0, 1.0])
        correction.refit(History(), np.array([1.0]))


def test_correction_before_the_first_fit_only_clips():
    correction = PlattCorrection(window=8)
    correction.start()
    p = np.array([0.0, 0.3, 0.8, 1.0])
    np.testing.assert_allclose(correction.apply(p), [0.001, 0.3, 0.8, 0.999])
    np.testing.assert_allclose(correction.derivative(p), 1)


def test_fit_matches_hand_calculation():
    # logit(0.5) = 0, so a is only pulled to 1, and d solves 400 * (sigmoid(d) - 0.8) + d = 0.
    P, y = np.full((400, 2), 0.5), np.repeat([1, 0], [320, 80])
    correction = PlattCorrection(window=8)
    correction.start()
    correction.refit(make_history(P, y), np.array([0.5, 0.5]))

    assert correction.a == pytest.approx(1)
    assert correction.d == pytest.approx(1.3651, abs=5e-5)
    assert correction.apply(np.array([0.5]))[0] == pytest.approx(0.7966, abs=5e-5)
    assert correction.fitted == [(correction.a, correction.d)]


@pytest.mark.parametrize("seed", range(5))
def test_gradient_is_zero_at_the_fitted_point(seed):
    rng = np.random.default_rng(seed)
    q, y = rng.uniform(0.01, 0.99, 400), rng.integers(0, 2, 400)
    a, d = fit_platt(q, y)
    c = 1 / (1 + np.exp(-(a * logit(q) + d)))
    assert np.sum((c - y) * logit(q)) + (a - 1) == pytest.approx(0, abs=1e-6)
    assert np.sum(c - y) + d == pytest.approx(0, abs=1e-6)


def test_data_that_need_no_correction_leave_it_almost_neutral():
    rng = np.random.default_rng(0)
    q = rng.uniform(0.02, 0.98, 100_000)
    a, d = fit_platt(q, rng.random(q.size) < q)
    assert a == pytest.approx(1, abs=0.03)
    assert d == pytest.approx(0, abs=0.03)


def test_known_distortion_is_recovered():
    rng = np.random.default_rng(0)
    q = rng.uniform(0.02, 0.98, 100_000)
    p = 1 / (1 + np.exp(-(0.5 * logit(q) - 1)))
    a, d = fit_platt(q, rng.random(q.size) < p)
    assert (a, d) == pytest.approx((0.5, -1), abs=0.03)


@pytest.mark.parametrize("q", [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.0, 0.0]])
def test_extreme_data_give_finite_parameters(q):
    # In the first case the classes are separated perfectly and without the pull a is infinite.
    a, d = fit_platt(np.repeat(q, 200), np.repeat([0, 1], 200))
    assert np.isfinite([a, d]).all()


@pytest.mark.parametrize(("a", "d"), [(1, 0), (2, 0), (0.4, -1.5), (-0.5, 1)])
def test_slope_agrees_with_a_numerical_derivative(a, d):
    correction = PlattCorrection(window=8)
    correction.start()
    correction.a, correction.d = a, d
    q, h = np.linspace(0.01, 0.99, 50), 1e-6
    numerical = (correction.apply(q + h) - correction.apply(q - h)) / (2 * h)
    np.testing.assert_allclose(correction.derivative(q), numerical, rtol=1e-6)


def test_fit_uses_the_new_weights_and_only_the_window():
    rng = np.random.default_rng(0)
    P, y = rng.uniform(0.1, 0.9, (150, 2)), rng.integers(0, 2, 150)
    weights = np.array([0.8, 0.2])
    correction = PlattCorrection(window=2)
    correction.start()
    correction.refit(make_history(P, y), weights)
    assert (correction.a, correction.d) == fit_platt(P[50:] @ weights, y[50:])

    # With fewer batches than the window all of them are used.
    np.testing.assert_array_equal(revealed_data(make_history(P, y), 8)[0], P)


def test_default_window_uses_exactly_the_last_12_of_20_batches():
    window = load_fusion_settings(DEFAULT_CONFIG).correction_window
    assert window == 12
    rng = np.random.default_rng(0)
    P, y = rng.uniform(0.1, 0.9, (1000, 2)), rng.integers(0, 2, 1000)  # 20 batches of 50 rows
    weights = np.array([0.8, 0.2])

    def fitted(labels):
        correction = PlattCorrection(window)
        correction.start()
        correction.refit(make_history(P, labels), weights)
        return correction.a, correction.d

    assert fitted(y) == fit_platt(P[400:] @ weights, y[400:])
    for batch in range(20):
        changed = y.copy()
        changed[50 * batch] = 1 - changed[50 * batch]
        # Batches 0-7 are too old to matter, and every batch from 8 to 19 matters.
        assert (fitted(changed) == fitted(y)) == (batch < 8), f"label changed in batch {batch}"


def test_start_forgets_the_earlier_fits():
    correction = PlattCorrection(window=1)
    correction.start()
    correction.refit(make_history(np.full((50, 1), 0.5), np.ones(50, dtype=int)), np.array([1.0]))
    assert correction.d > 1
    correction.start()
    assert (correction.a, correction.d, correction.fitted) == (1, 0, [])


def test_impossible_window_is_rejected():
    with pytest.raises(ValueError, match="window must be at least 1"):
        PlattCorrection(0)
