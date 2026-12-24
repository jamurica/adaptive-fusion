import numpy as np
import pytest
from helpers import BATCH_SIZE, make_stream, reverse_labels_from

from adaptive_fusion import stacking
from adaptive_fusion.config import Config
from adaptive_fusion.correction import NoCorrection, PlattCorrection, fit_platt
from adaptive_fusion.fusion import combine
from adaptive_fusion.loss_weighting import LossWeighting
from adaptive_fusion.prequential import run
from adaptive_fusion.stacking import Stacking
from adaptive_fusion.stream import Stream

TUNING = 4  # tuning batches in the small stream, which has 8 batches


def rows(batch):
    return slice(batch * BATCH_SIZE, (batch + 1) * BATCH_SIZE)


def run_stacking(stream, inputs="logit", label_delay=0, correction=None, C=1.0):
    method = Stacking(TUNING, inputs, C)
    config = Config(seed=0, batch_size=BATCH_SIZE, label_delay=label_delay)
    return run(stream, method, correction or NoCorrection(), config), method


@pytest.mark.parametrize("inputs", ["probability", "logit"])
@pytest.mark.parametrize("label_delay", [0, 2])
def test_equal_weights_come_first_and_then_one_regression(inputs, label_delay):
    stream = make_stream()
    result, method = run_stacking(stream, inputs, label_delay)
    first = TUNING + label_delay  # the first batch predicted by the regression
    before, after = slice(0, first * BATCH_SIZE), slice(first * BATCH_SIZE, None)

    np.testing.assert_allclose(result.fused[before], stream.P[before].mean(axis=1))
    X = stream.P if inputs == "probability" else np.log(stream.P / (1 - stream.P))
    z = X @ method.model.coef_[0] + method.model.intercept_[0]
    np.testing.assert_allclose(result.fused[after], 1 / (1 + np.exp(-z[after])))
    assert not np.allclose(result.fused[after], stream.P[after].mean(axis=1))


@pytest.mark.parametrize("inputs", ["probability", "logit"])
def test_regression_solves_the_penalised_problem_on_the_tuning_batches(inputs):
    # At the minimum of C * sum of Log Loss + 0.5 * ||b||^2 the gradient is zero. The intercept
    # is not penalised.
    stream, C = make_stream(), 0.5
    _, method = run_stacking(stream, inputs, C=C)
    tuning = slice(0, TUNING * BATCH_SIZE)
    X = stream.P if inputs == "probability" else np.log(stream.P / (1 - stream.P))
    coefficients, intercept = method.model.coef_[0], method.model.intercept_[0]
    p = 1 / (1 + np.exp(-(X[tuning] @ coefficients + intercept)))
    error = p - stream.y[tuning]
    np.testing.assert_allclose(C * X[tuning].T @ error + coefficients, 0, atol=1e-5)
    assert error.sum() == pytest.approx(0, abs=1e-5)


def test_regression_does_not_depend_on_later_labels():
    stream = make_stream()
    before, method = run_stacking(stream)
    coefficients = method.model.coef_.copy()
    after, method = run_stacking(reverse_labels_from(stream, TUNING))
    np.testing.assert_array_equal(before.fused, after.fused)
    np.testing.assert_array_equal(coefficients, method.model.coef_)
    # Labels of the last tuning batch do matter, so the comparison above is not empty.
    _, method = run_stacking(reverse_labels_from(stream, TUNING - 1))
    assert not np.allclose(coefficients, method.model.coef_)


@pytest.mark.parametrize("label_delay", [0, 2])
def test_correction_recalculates_its_window_with_the_current_way_of_combining(label_delay):
    # Equal weights are the way of combining until the last tuning batch is revealed. From then on
    # it is the regression, also for the older batches in the window of 3.
    stream, window = make_stream(), 3
    correction = PlattCorrection(window)
    result, method = run_stacking(stream, label_delay=label_delay, correction=correction)
    equal, regression = stream.P.mean(axis=1), method.combine(stream.P, np.full(3, 1 / 3))

    n_revealed = 8 - label_delay
    assert len(correction.fitted) == n_revealed
    recalculated = 0
    for newest in range(n_revealed):
        known = slice(max(0, newest - window + 1) * BATCH_SIZE, (newest + 1) * BATCH_SIZE)
        q = equal if newest < TUNING - 1 else regression
        expected = pytest.approx(fit_platt(q[known], stream.y[known]))
        assert correction.fitted[newest] == expected, f"labels up to batch {newest}"
        if not np.allclose(result.fused[known], q[known]):
            assert correction.fitted[newest] != pytest.approx(
                fit_platt(result.fused[known], stream.y[known])
            )
            recalculated += 1
    # The window holds predictions made with equal weights for at least window fits after the
    # regression, so the test is not empty.
    assert recalculated >= window


def test_methods_with_weights_are_corrected_with_the_new_weights():
    stream, correction = make_stream(), PlattCorrection(3)
    result = run(stream, LossWeighting(2, 5), correction, Config(seed=0, batch_size=BATCH_SIZE))
    known = slice(4 * BATCH_SIZE, 7 * BATCH_SIZE)  # revealed when batch 7 is predicted
    q = combine(stream.P[known], result.weights[7])
    assert correction.fitted[6] == pytest.approx(fit_platt(q, stream.y[known]))
    assert correction.fitted[6] != pytest.approx(fit_platt(result.fused[known], stream.y[known]))


@pytest.mark.parametrize("inputs", ["probability", "logit"])
def test_extreme_probabilities_give_finite_predictions(inputs):
    rng = np.random.default_rng(0)
    P = np.column_stack([rng.integers(0, 2, 40), rng.uniform(size=40)])
    stream = Stream(P=P, y=rng.integers(0, 2, 40), X=np.zeros((40, 1)))
    result, _ = run_stacking(stream, inputs, correction=PlattCorrection(3), C=100)
    assert np.all((result.fused >= 0) & (result.fused <= 1))


def test_a_fit_that_stops_too_early_is_reported(monkeypatch):
    _, method = run_stacking(make_stream())
    assert method.converged
    monkeypatch.setattr(stacking, "MAX_ITERATIONS", 1)
    _, method = run_stacking(make_stream())
    assert not method.converged


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((0, "logit", 1), "n_tuning_batches must be at least 1"),
        ((4, "odds", 1), "inputs must be one of"),
        ((4, "logit", 0), "C must be positive"),
    ],
)
def test_impossible_settings_are_rejected(arguments, message):
    with pytest.raises(ValueError, match=message):
        Stacking(*arguments)
