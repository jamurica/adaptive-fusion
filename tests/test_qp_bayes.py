import numpy as np
import pytest
from helpers import make_stream
from test_constant_step import fixed_correction
from test_correction import make_history

from adaptive_fusion.constant_step import tangent_errors
from adaptive_fusion.correction import NoCorrection
from adaptive_fusion.qp_bayes import QPBayes, linear_model
from adaptive_fusion.simplex import minimise_on_simplex


def one_step(P, y, drift, start_variance, correction=None, **options):
    """Return the method and its weights after one batch from equal weights."""
    method = QPBayes(drift, start_variance, **options)
    equal = method.start(P.shape[1])
    correction = correction or NoCorrection()
    return method, method.update(equal, make_history(P, y, batch_size=len(y)), correction)


def constant_step_weights(P, y, penalty):
    """Return the minimum of w'Rw + penalty * ||w - equal||^2 on the simplex."""
    E, n_models = P - y[:, None], P.shape[1]
    R = E.T @ E / len(E)
    return minimise_on_simplex(
        R + penalty * np.eye(n_models), np.full(n_models, penalty / n_models)
    )


def test_first_step_matches_hand_calculation():
    # Labels are 0, so P holds the errors, and 50 rows give R = [[0.185, 0.155], [0.155, 0.225]].
    R = np.array([[0.185, 0.155], [0.155, 0.225]])
    x1 = np.sqrt(0.185)
    x2 = 0.155 / x1
    spread = np.sqrt(0.225 - x2**2)
    P = np.column_stack([np.full(50, x1), x2 + spread * np.tile([1, -1], 25)])
    np.testing.assert_allclose(P.T @ P / 50, R)

    penalty = 1 / (5.6 * 50 * 0.01)
    assert penalty == pytest.approx(0.3571, abs=5e-5)
    _, weights = one_step(P, np.zeros(50, dtype=int), drift=0.004, start_variance=0.006)
    np.testing.assert_allclose(weights, [0.5246, 0.4754], atol=5e-5)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("n_models", [2, 3, 4])
def test_first_step_equals_the_constant_step_problem(seed, n_models):
    rng = np.random.default_rng(seed)
    n_rows = int(rng.integers(5, 80))
    drift, start_variance = rng.uniform(0.0001, 0.1, 2)
    P, y = rng.uniform(size=(n_rows, n_models)), rng.integers(0, 2, n_rows)
    _, weights = one_step(P, y, drift, start_variance)
    penalty = 1 / (5.6 * n_rows * (start_variance + drift))
    np.testing.assert_allclose(weights, constant_step_weights(P, y, penalty), atol=1e-9)


def test_linear_model_gives_the_tangent_errors_of_p4():
    stream, correction = make_stream(), fixed_correction(a=1.7, d=-0.4)
    old = np.array([0.2, 0.5, 0.3])
    A, b = linear_model(stream.P, stream.y, old, correction)
    E = tangent_errors(stream.P, stream.y, old, correction)
    np.testing.assert_allclose(A - b[:, None], E)
    # Without a correction A = P and b = y.
    A, b = linear_model(stream.P, stream.y, old, NoCorrection())
    np.testing.assert_allclose(A, stream.P)
    np.testing.assert_allclose(b, stream.y, atol=1e-15)


def test_update_equals_the_kalman_filter():
    # The same state from the other textbook form: gain = S P' (P S P' + I / 5.6)^-1.
    rng = np.random.default_rng(0)
    P, y = rng.uniform(size=(20, 3)), rng.integers(0, 2, 20)
    method, _ = one_step(P, y, drift=0.01, start_variance=0.1)
    prior = 0.11 * np.eye(3)
    gain = prior @ P.T @ np.linalg.inv(P @ prior @ P.T + np.eye(20) / 5.6)
    np.testing.assert_allclose(method.mean, 1 / 3 + gain @ (y - P.mean(axis=1)))
    np.testing.assert_allclose(method.covariance, (np.eye(3) - gain @ P) @ prior, atol=1e-12)


def test_state_is_not_projected_on_the_simplex():
    # The label is always 1 and both models are too low, so the best sum of weights is above 1.
    P = np.random.default_rng(0).uniform(0.3, 0.6, size=(50, 2))
    method, weights = one_step(P, np.ones(50, dtype=int), drift=0.03, start_variance=0.1)
    assert method.mean.sum() > 1.2
    assert weights.sum() == pytest.approx(1)


def test_original_version_ignores_the_correction():
    rng = np.random.default_rng(0)
    P, y = rng.uniform(size=(50, 3)), rng.integers(0, 2, 50)
    strong = fixed_correction(a=0.4, d=-1.5)
    _, plain = one_step(P, y, 0.01, 0.1)
    _, original = one_step(P, y, 0.01, 0.1, strong, see_correction=False)
    _, seeing = one_step(P, y, 0.01, 0.1, strong)
    np.testing.assert_allclose(original, plain)
    assert not np.allclose(seeing, plain)


@pytest.mark.parametrize(
    ("drift", "start_variance", "message"),
    [
        (-0.1, 0.1, "drift must not be negative"),
        (float("nan"), 0.1, "drift must not be negative"),
        (0.1, 0, "start_variance must be positive"),
    ],
)
def test_impossible_settings_are_rejected(drift, start_variance, message):
    with pytest.raises(ValueError, match=message):
        QPBayes(drift, start_variance)
