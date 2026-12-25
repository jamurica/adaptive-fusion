import numpy as np
import pytest

from adaptive_fusion.config import Config
from adaptive_fusion.correction import NoCorrection
from adaptive_fusion.dma import (
    DynamicModelAveraging,
    batch_log_likelihoods,
    dma_update,
    flatten,
)
from adaptive_fusion.prequential import run
from adaptive_fusion.stream import Stream

STATE = np.array([0.7, 0.3])
P = np.array([[0.8, 0.6]])


def likelihoods(label):
    return batch_log_likelihoods(P, np.array([label]))


def test_flattening_matches_hand_calculation():
    np.testing.assert_allclose(flatten(STATE, 0.9), [0.682, 0.318], atol=5e-4)
    np.testing.assert_allclose(flatten(STATE, 1), STATE)


@pytest.mark.parametrize(("label", "expected"), [(1, [0.741, 0.259]), (0, [0.517, 0.483])])
def test_update_matches_hand_calculation(label, expected):
    weights, alpha = dma_update(STATE, likelihoods(label), 0.9, switching=False)
    np.testing.assert_allclose(weights, expected, atol=5e-4)
    assert alpha == 0.9


@pytest.mark.parametrize(("label", "expected"), [(1, 1), (0, 0.9)])
def test_switching_takes_the_larger_evidence(label, expected):
    # Class 1: 0.7 * 0.8 + 0.3 * 0.6 = 0.740 beats 0.736. Class 0: 0.264 beats 0.260.
    weights, alpha = dma_update(STATE, likelihoods(label), 0.9, switching=True)
    assert alpha == expected
    constant, _ = dma_update(STATE, likelihoods(label), expected, switching=False)
    np.testing.assert_allclose(weights, constant)


@pytest.mark.parametrize("n_models", [2, 3, 4])
def test_ties_take_no_forgetting(n_models):
    # Equal weights are not changed by flattening, so both values give the same evidence.
    rng, equal = np.random.default_rng(0), np.full(n_models, 1 / n_models)
    for _ in range(100):
        values = batch_log_likelihoods(rng.uniform(size=(50, n_models)), rng.integers(0, 2, 50))
        assert dma_update(equal, values, 0.5, switching=True)[1] == 1
    # The same happens when all models say the same.
    assert dma_update(STATE, np.full(2, -345.6), 0.5, switching=True)[1] == 1


def test_likelihoods_are_summed_in_logarithms_and_clipped():
    y = np.array([1, 0, 1])
    values = batch_log_likelihoods(np.array([[0.8, 0.0], [0.4, 0.0], [0.5, 1.0]]), y)
    expected = [np.log(0.8 * 0.6 * 0.5), np.log(0.001) + 2 * np.log(0.999)]
    np.testing.assert_allclose(values, expected)


def test_weights_of_the_next_batch_are_flattened_after_the_added_constant():
    stream = Stream(P=[[0.8, 0.6], [0.8, 0.6]], y=[0, 0], X=[[0.0], [0.0]])
    method = DynamicModelAveraging(0.5, switching=False)
    result = run(stream, method, NoCorrection(), Config(seed=0, batch_size=1))
    # From equal weights: 0.2 and 0.4 give 1/3 and 2/3. Then 0.0005 is added to each of them.
    state = np.array([1 / 3 + 0.0005, 2 / 3 + 0.0005]) / 1.001
    np.testing.assert_allclose(result.weights[1], np.sqrt(state) / np.sqrt(state).sum())


def test_the_forecast_after_a_batch_uses_the_alpha_chosen_for_that_batch():
    stream = Stream(P=[[0.8, 0.6]] * 3, y=[1, 0, 1], X=np.zeros((3, 1)))
    method = DynamicModelAveraging(0.5, switching=True)
    weights = run(stream, method, NoCorrection(), Config(seed=0, batch_size=1)).weights
    # Equal weights are a tie, so nothing is forgotten and the next weights are not flattened.
    first = np.array([0.8 / 1.4 + 0.0005, 0.6 / 1.4 + 0.0005]) / 1.001
    np.testing.assert_allclose(weights[1], first)
    # Label 0 has the evidence 0.2 * 0.571 + 0.4 * 0.429 = 0.286 without forgetting. After
    # flattening to (0.536, 0.464) it is 0.293, so the past is flattened before and after it.
    flat = np.sqrt(first) / np.sqrt(first).sum()
    second = flat * [0.2, 0.4]
    second = (second / second.sum() + 0.0005) / 1.001
    np.testing.assert_allclose(weights[2], np.sqrt(second) / np.sqrt(second).sum())


def test_no_weight_is_lost_even_after_a_hopeless_batch():
    P = np.tile([0.999, 0.001], (1000, 1))
    stream = Stream(P=P, y=np.ones(1000), X=np.zeros((1000, 1)))
    method = DynamicModelAveraging(0.99, switching=True)
    run(stream, method, NoCorrection(), Config(seed=0, batch_size=50))
    np.testing.assert_allclose(method.state, [1.0005 / 1.001, 0.0005 / 1.001])


@pytest.mark.parametrize("forgetting", [0, 1.1, float("nan")])
def test_impossible_forgetting_is_rejected(forgetting):
    with pytest.raises(ValueError, match=r"forgetting must lie in \(0, 1\]"):
        DynamicModelAveraging(forgetting, switching=False)
