import numpy as np
import pytest
from test_constant_step import fixed_correction
from test_correction import make_history

from adaptive_fusion.boa import BernsteinOnlineAggregation
from adaptive_fusion.correction import NoCorrection

EQUAL = np.array([0.5, 0.5])


def one_step(P, y, forgetting=0.0, fixed_share=0.0, correction=None):
    method = BernsteinOnlineAggregation(forgetting, fixed_share)
    method.start(len(P[0]))
    history = make_history(np.array(P), np.array(y), batch_size=len(y))
    return method, method.update(EQUAL, history, correction or NoCorrection())


@pytest.mark.parametrize(
    ("fixed_share", "expected"), [(0, [0.7311, 0.2689]), (0.02, [0.7264, 0.2736])]
)
def test_step_matches_hand_calculation(fixed_share, expected):
    # The errors are -0.2, -0.6 and -0.4 for the mix, so the advantages are 0.16 and -0.16.
    method, weights = one_step([[0.8, 0.4]], [1], fixed_share=fixed_share)
    np.testing.assert_allclose(method.range, [0.16, 0.16])
    np.testing.assert_allclose(method.variation, [0.0256, 0.0256])
    np.testing.assert_allclose(method.regret, [0.08, -0.24])  # so eta = 3.125 for both models
    np.testing.assert_allclose(weights, expected, atol=5e-5)


def test_second_batch_forgets_part_of_the_state():
    method, weights = one_step([[0.8, 0.4]], [1], forgetting=0.1)
    # The second batch says nothing: both models are the same, so all advantages are 0.
    history = make_history(np.array([[0.8, 0.4], [0.5, 0.5]]), np.array([1, 1]), batch_size=1)
    after = method.update(weights, history, NoCorrection())
    np.testing.assert_allclose(method.range, 0.9 * 0.16)
    np.testing.assert_allclose(method.variation, 0.9 * 0.0256)
    np.testing.assert_allclose(method.regret, [0.9 * 0.08, 0.9 * -0.24])
    eta = min(0.5 / 0.144, np.sqrt(np.log(2) / 0.02304))
    odds = np.exp(eta * 0.9 * (0.08 + 0.24))
    np.testing.assert_allclose(after, [odds / (1 + odds), 1 / (1 + odds)])


def test_unstable_advantage_lowers_the_learning_rate():
    # The same models are better by turns, so V grows and eta falls below 0.5 / Z.
    P, y = np.tile([[0.8, 0.4]], (50, 1)), np.tile([1, 0], 25)
    method, _ = one_step(P, y)
    assert np.all(np.sqrt(np.log(2) / method.variation) < 0.5 / method.range)


def test_errors_see_the_correction():
    P, y = [[0.8, 0.4], [0.3, 0.6]], [1, 0]
    _, plain = one_step(P, y)
    _, corrected = one_step(P, y, correction=fixed_correction(a=0.4, d=-1.5))
    assert not np.allclose(plain, corrected)


def test_single_model_keeps_the_whole_weight():
    method = BernsteinOnlineAggregation(0.1, 0.02)
    weights = method.start(1)
    history = make_history(np.array([[0.8]]), np.array([1]))
    np.testing.assert_array_equal(method.update(weights, history, NoCorrection()), [1.0])


@pytest.mark.parametrize(
    ("forgetting", "fixed_share", "message"),
    [
        (1.0, 0, r"forgetting must lie in \[0, 1\)"),
        (-0.1, 0, r"forgetting must lie in \[0, 1\)"),
        (0, 1.1, r"fixed_share must lie in \[0, 1\]"),
    ],
)
def test_impossible_settings_are_rejected(forgetting, fixed_share, message):
    with pytest.raises(ValueError, match=message):
        BernsteinOnlineAggregation(forgetting, fixed_share)
