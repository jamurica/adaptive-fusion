"""Properties shared by the methods that change the weights after every batch."""

from functools import partial

import numpy as np
import pytest
from helpers import BATCH_SIZE, make_stream

from adaptive_fusion.boa import BernsteinOnlineAggregation
from adaptive_fusion.config import Config
from adaptive_fusion.constant_step import ConstantStep
from adaptive_fusion.correction import NoCorrection, PlattCorrection
from adaptive_fusion.dma import DynamicModelAveraging
from adaptive_fusion.fusion import check_weights
from adaptive_fusion.loss_weighting import LossWeighting
from adaptive_fusion.prequential import run
from adaptive_fusion.qp_bayes import QPBayes
from adaptive_fusion.stream import Stream

# Typical settings and the most extreme ones of the grids.
METHODS = {
    "constant step": partial(ConstantStep, 2, 0.5),
    "constant step, slow": partial(ConstantStep, 32, 0.01),
    "loss weighting": partial(LossWeighting, 4, 20),
    "loss weighting, high power": partial(LossWeighting, 4, 320),
    "DMA": partial(DynamicModelAveraging, 0.5, switching=False),
    "DMA, slow": partial(DynamicModelAveraging, 0.99, switching=False),
    "DMA, switching": partial(DynamicModelAveraging, 0.5, switching=True),
    "DMA, no forgetting": partial(DynamicModelAveraging, 1, switching=False),
    "DMA, no forgetting, switching": partial(DynamicModelAveraging, 1, switching=True),
    "QP-Bayes": partial(QPBayes, 0.0001, 0.01),
    "QP-Bayes, fast": partial(QPBayes, 0.1, 0.1),
    "QP-Bayes, no drift": partial(QPBayes, 0, 0.1),
    "QP-Bayes, no drift, low variance": partial(QPBayes, 0, 0.01),
    "QP-Bayes, original": partial(QPBayes, 0.1, 0.1, see_correction=False),
    "QP-Bayes, original, no drift": partial(QPBayes, 0, 0.1, see_correction=False),
    "BOA": partial(BernsteinOnlineAggregation, 0, 0),
    "BOA, fast": partial(BernsteinOnlineAggregation, 0.5, 0.02),
}
all_methods = pytest.mark.parametrize("make_method", METHODS.values(), ids=METHODS)


def small_config(label_delay=0):
    return Config(seed=0, batch_size=BATCH_SIZE, label_delay=label_delay)


def extreme_stream():
    """Return 40 batches with 5 models: always right, always wrong, 0 or 1 at random, 0, 1."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 40 * BATCH_SIZE)
    random = rng.integers(0, 2, y.size)
    P = np.column_stack([y, 1 - y, random, np.zeros(y.size), np.ones(y.size)])
    return Stream(P=P, y=y, X=np.zeros((y.size, 1)))


@all_methods
@pytest.mark.parametrize("columns", [[0, 1, 2, 3, 4], [1, 3, 4], [0, 2], [1, 2]])
def test_weights_stay_on_the_simplex_for_probabilities_0_and_1(make_method, columns):
    stream = extreme_stream()
    stream = Stream(P=stream.P[:, columns], y=stream.y, X=stream.X)
    # NumPy reports overflow, division by zero and similar problems as errors here.
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        result = run(stream, make_method(), PlattCorrection(12), small_config())
    for weights in result.weights:
        check_weights(weights, len(columns))
    assert np.all(np.isfinite(result.corrected))


@all_methods
def test_model_that_is_always_right_gets_the_most(make_method):
    result = run(extreme_stream(), make_method(), NoCorrection(), small_config())
    assert np.argmax(result.weights[-1]) == 0


@all_methods
@pytest.mark.parametrize("label_delay", [0, 2])
def test_identical_models_keep_equal_weights(make_method, label_delay):
    rng = np.random.default_rng(0)
    p = rng.uniform(size=1000)
    stream = Stream(P=np.tile(p[:, None], (1, 4)), y=rng.random(1000) < p, X=np.zeros((1000, 1)))
    result = run(stream, make_method(), PlattCorrection(12), small_config(label_delay))
    np.testing.assert_allclose(result.weights, 0.25, atol=1e-9)


def long_stream():
    """Return 200 batches of 50 rows, in which the best of four models changes in the middle."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.98, size=10_000)
    noise = np.where(
        np.arange(p.size)[:, None] < 5000, [0.02, 0.1, 0.2, 0.3], [0.3, 0.2, 0.1, 0.02]
    )
    P = np.clip(p[:, None] + noise * rng.normal(size=(p.size, 4)), 0, 1)
    return Stream(P=P, y=rng.random(p.size) < p, X=np.zeros((p.size, 1)))


NO_FORGETTING = [name for name in METHODS if "no drift" in name or "no forgetting" in name]


@pytest.mark.parametrize("name", [*NO_FORGETTING, "BOA"])
def test_methods_that_never_forget_give_proper_weights_over_a_long_run(name):
    config = Config(seed=0, batch_size=50)
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        result = run(long_stream(), METHODS[name](), PlattCorrection(12), config)
    assert len(result.weights) == 200
    for weights in result.weights:
        check_weights(weights, 4)
    assert np.all(np.isfinite(result.corrected))
    # The weights really react to the data, so the checks above are not empty.
    assert np.ptp(result.weights, axis=0).max() > 0.1


def test_switching_changes_nothing_without_forgetting():
    config = Config(seed=0, batch_size=50)
    constant, switching = (
        run(long_stream(), DynamicModelAveraging(1, s), PlattCorrection(12), config)
        for s in (False, True)
    )
    np.testing.assert_array_equal(constant.weights, switching.weights)
    np.testing.assert_array_equal(constant.corrected, switching.corrected)


# --- Every revealed batch enters the state exactly once ---

ADDED = 0.001


def dma_by_formula(P, y, weights, state):
    pi = state[0]
    f = np.prod(np.where(y[:, None] == 1, P, 1 - P), axis=0)
    pi = pi**0.9 / np.sum(pi**0.9) * f
    pi = (pi / pi.sum() + ADDED / 3) / (1 + ADDED)
    return pi**0.9 / np.sum(pi**0.9), (pi,)


def qp_bayes_by_formula(P, y, weights, state):
    mu, S = state
    K = np.linalg.inv(S + 0.01 * np.eye(3))
    S = np.linalg.inv(K + 5.6 * P.T @ P)
    mu = S @ (K @ mu + 5.6 * P.T @ y)
    # Only the weights need the solver. The state does not depend on them.
    return None, (mu, S)


def boa_by_formula(P, y, weights, state):
    R, V, Z = state
    e = P - y[:, None]
    mixed = e @ weights
    for j in range(3):
        r = 2 * mixed * (mixed - e[:, j])
        Z[j] = max(0.9 * Z[j], np.max(np.abs(r)))
        V[j] = 0.9 * V[j] + np.sum(r**2)
        eta = min(0.5 / Z[j], np.sqrt(np.log(3) / V[j]))
        R[j] = 0.9 * R[j] + np.sum(r * (1 - eta * r))
    eta = np.minimum(0.5 / Z, np.sqrt(np.log(3) / V))
    u = eta * np.exp(eta * R)
    return 0.98 * u / u.sum() + 0.02 / 3, (R, V, Z)


SINGLE_PASS = {
    "DMA": (
        partial(DynamicModelAveraging, 0.9, switching=False),
        dma_by_formula,
        lambda: (np.full(3, 1 / 3),),
        lambda method: (method.state,),
    ),
    "QP-Bayes": (
        partial(QPBayes, 0.01, 0.1),
        qp_bayes_by_formula,
        lambda: (np.full(3, 1 / 3), 0.1 * np.eye(3)),
        lambda method: (method.mean, method.covariance),
    ),
    "BOA": (
        partial(BernsteinOnlineAggregation, 0.1, 0.02),
        boa_by_formula,
        lambda: (np.zeros(3), np.zeros(3), np.full(3, 1e-6)),
        lambda method: (method.regret, method.variation, method.range),
    ),
}
single_pass = pytest.mark.parametrize("name", SINGLE_PASS)


def check_single_pass(name, method, label_delay):
    """Compare the final state with the formulas applied once to every revealed batch, in order."""
    _, formula, start, state_of = SINGLE_PASS[name]
    stream = make_stream()
    result = run(stream, method, NoCorrection(), small_config(label_delay))

    weights, state = np.full(3, 1 / 3), start()
    for batch in range(8 - label_delay):
        rows = slice(batch * BATCH_SIZE, (batch + 1) * BATCH_SIZE)
        weights, state = formula(stream.P[rows], stream.y[rows], weights, state)
        used_in = batch + label_delay + 1
        if weights is not None and used_in < 8:
            np.testing.assert_allclose(result.weights[used_in], weights, err_msg=f"{used_in}")
    for actual, expected in zip(state_of(method), state, strict=True):
        np.testing.assert_allclose(actual, expected, err_msg="state")


@single_pass
@pytest.mark.parametrize("label_delay", [0, 2])
def test_every_revealed_batch_enters_the_state_exactly_once(name, label_delay):
    check_single_pass(name, SINGLE_PASS[name][0](), label_delay)


@single_pass
def test_single_pass_check_catches_a_batch_used_twice(name):
    method = SINGLE_PASS[name][0]()
    proper_update, updates = method.update, []

    def update_with_one_repetition(previous_weights, history, correction):
        updates.append(history.newest_revealed)
        weights = proper_update(previous_weights, history, correction)
        # The error: batch 3 enters the state for the second time.
        return proper_update(weights, history, correction) if updates[-1] == 3 else weights

    method.update = update_with_one_repetition
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        check_single_pass(name, method, label_delay=2)
    assert 3 in updates


@all_methods
def test_label_delay_only_shifts_the_weights(make_method):
    # Six batches are revealed with the delay of 2. The weights must be the same as without the
    # delay, two batches later, also when the method sees the correction.
    prompt = run(make_stream(), make_method(), PlattCorrection(3), small_config())
    delayed = run(make_stream(), make_method(), PlattCorrection(3), small_config(2))
    np.testing.assert_array_equal(delayed.weights[2:], prompt.weights[:6])
    np.testing.assert_allclose(delayed.weights[:3], 1 / 3)
