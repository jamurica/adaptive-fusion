import numpy as np
import pytest
from helpers import make_stream

from adaptive_fusion.config import Config
from adaptive_fusion.constant_step import ConstantStep, step_weights, tangent_errors
from adaptive_fusion.correction import NoCorrection, PlattCorrection
from adaptive_fusion.fusion import check_weights
from adaptive_fusion.history import History
from adaptive_fusion.prequential import run
from adaptive_fusion.stream import Stream

# Errors of two models in four rows: E'E / 4 = [[0.185, 0.155], [0.155, 0.225]], m_bar = 0.05.
HAND_ERRORS = np.array([[0.6, 0.2], [0.5, 0.7], [0.3, 0.1], [0.2, 0.6]])
EQUAL = np.array([0.5, 0.5])


def fixed_correction(a, d):
    """Return a Platt correction with the given parameters, without fitting."""
    correction = PlattCorrection(window=8)
    correction.start()
    correction.a, correction.d = a, d
    return correction


# --- One step ---


def test_hand_errors_give_the_expected_matrix():
    R = HAND_ERRORS.T @ HAND_ERRORS / 4
    np.testing.assert_allclose(R, [[0.185, 0.155], [0.155, 0.225]])
    assert np.var(HAND_ERRORS, axis=1, ddof=1).mean() == pytest.approx(0.05)


@pytest.mark.parametrize(("step", "expected"), [(0.2, [0.54, 0.46]), (1.0, [0.7, 0.3])])
def test_step_matches_hand_calculation(step, expected):
    # The best weights are (0.7, 0.3), so 20% of the way from (0.5, 0.5) is (0.54, 0.46).
    np.testing.assert_allclose(step_weights(HAND_ERRORS, EQUAL, step), expected)


def test_method_uses_only_the_batches_of_its_window():
    # All labels are 0, so the probabilities are the errors. The older batch must be ignored.
    history = History()
    for P in ([[0.1, 0.9]] * 4, HAND_ERRORS):
        history.add(X=np.zeros((4, 1)), P=P, weights=EQUAL, fused=[0.5] * 4, corrected=[0.5] * 4)
    history.reveal(0, [0] * 4)
    history.reveal(1, [0] * 4)

    weights = ConstantStep(window=1, step=0.2).update(EQUAL, history, NoCorrection())
    np.testing.assert_allclose(weights, [0.54, 0.46])
    wider = ConstantStep(window=2, step=0.2).update(EQUAL, history, NoCorrection())
    assert not np.allclose(wider, weights)


@pytest.mark.parametrize("step", [0.05, 0.5, 1.0])
def test_equal_models_leave_the_weights_unchanged(step):
    E = np.random.default_rng(0).normal(size=(50, 1)) @ np.ones((1, 3))
    weights = np.array([0.2, 0.5, 0.3])
    np.testing.assert_array_equal(step_weights(E, weights, step), weights)


def test_very_small_step_almost_does_not_move_the_weights():
    E = np.random.default_rng(0).normal(size=(50, 4))
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    moved = step_weights(E, weights, 1e-6)
    assert 0 < np.linalg.norm(moved - weights) < 1e-5


def test_single_model_keeps_the_whole_weight():
    np.testing.assert_array_equal(step_weights(np.ones((5, 1)), np.array([1.0]), 0.5), [1.0])


@pytest.mark.parametrize("see_correction", [True, False])
@pytest.mark.parametrize("step", [0.05, 0.5, 1.0])
def test_weights_stay_on_the_simplex_and_change(step, see_correction):
    method = ConstantStep(2, step, see_correction)
    result = run(make_stream(), method, PlattCorrection(3), Config(seed=0, batch_size=5))
    for weights in result.weights:
        check_weights(weights, 3)
    np.testing.assert_allclose(result.weights[0], 1 / 3)
    assert not np.allclose(result.weights[1:], 1 / 3)


@pytest.mark.parametrize(
    ("window", "step", "message"),
    [
        (0, 0.5, "window must be at least 1"),
        (2, 0.0, r"step must lie in \(0, 1\]"),
        (2, 1.1, r"step must lie in \(0, 1\]"),
        (2, float("nan"), r"step must lie in \(0, 1\]"),
    ],
)
def test_impossible_settings_are_rejected(window, step, message):
    with pytest.raises(ValueError, match=message):
        ConstantStep(window, step)


# --- Errors that see the correction ---


def test_tangent_matches_hand_calculation():
    # q0 = 0.6 and c(q0) = 0.6923 with the slope 1.7751.
    correction = fixed_correction(a=2.0, d=0.0)
    q0 = np.array([0.6])
    assert correction.apply(q0)[0] == pytest.approx(0.6923, abs=5e-5)
    assert correction.derivative(q0)[0] == pytest.approx(1.7751, abs=5e-5)
    E = tangent_errors(np.array([[0.8, 0.4]]), np.array([1]), EQUAL, correction)
    np.testing.assert_allclose(E, [[0.0473, -0.6627]], atol=5e-5)


def test_errors_without_a_correction_are_p_minus_y():
    stream = make_stream()
    expected = stream.P - stream.y[:, None]
    weights = np.array([0.2, 0.5, 0.3])
    for correction in (NoCorrection(), fixed_correction(a=1.0, d=0.0)):
        E = tangent_errors(stream.P, stream.y, weights, correction)
        np.testing.assert_allclose(E, expected, atol=1e-12)


def test_errors_mixed_with_the_old_weights_give_the_real_error():
    # The tangent touches the correction at q0, so there it is exact.
    stream, weights = make_stream(), np.array([0.2, 0.5, 0.3])
    correction = fixed_correction(a=1.7, d=-0.4)
    E = tangent_errors(stream.P, stream.y, weights, correction)
    np.testing.assert_allclose(E @ weights, correction.apply(stream.P @ weights) - stream.y)


def test_switch_changes_the_weights_only_when_there_is_a_correction():
    # Both models are too high for these labels, so the correction moves far from c(q) = q.
    rng = np.random.default_rng(1)
    P = rng.uniform(0.3, 0.95, size=(60, 2))
    stream = Stream(P=P, y=rng.random(60) < 0.6 * P[:, 0] ** 2, X=np.zeros((60, 1)))
    config = Config(seed=0, batch_size=10)

    def weights(see_correction, correction):
        return run(stream, ConstantStep(2, 0.5, see_correction), correction, config).weights

    np.testing.assert_allclose(weights(True, NoCorrection()), weights(False, NoCorrection()))
    assert not np.allclose(weights(True, PlattCorrection(3)), weights(False, PlattCorrection(3)))
    # Weights that ignore the correction are the same as without any correction.
    np.testing.assert_array_equal(
        weights(False, PlattCorrection(3)), weights(False, NoCorrection())
    )
